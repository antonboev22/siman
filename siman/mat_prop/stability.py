import os
import glob
from itertools import combinations
import numpy as np
import pandas as pd
from mp_api.client import MPRester
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import ComputedEntry
from pymatgen.analysis.phase_diagram import PhaseDiagram

# SIMAN core imports
from siman.header import db
from siman.calc_manage import add, res
from siman.inout import smart_structure_read
from siman.core.structure import Structure


class SimanPhaseDiagram:
    """
    Automated wrapper for SIMAN and Materials Project (MP) to evaluate thermodynamic
    stability (energy above hull) and decomposition pathways of target crystal structures.

    Workflow:
    1. Automatically detects chemical elements from target SIMAN Structure objects.
    2. Queries Materials Project for all subsystems and selects compact polymorphs
       (prioritizing smaller unit cells within a given energy tolerance).
    3. Automatically builds diatomic gas dimers in a cubic box for gaseous elements.
    4. Runs uniform volume-scaling relaxations (version 100) in SIMAN using a single
       consistent parameter set (`ise`) across all reference and target phases.
    5. Reads converged energies, constructs the convex hull via Pymatgen, and exports
       a summary table of decomposition reactions.
    """

    # Equilibrium bond lengths (Angstrom) for auto-generated gas dimers
    GAS_BONDS = {
        "O": 1.21,
        "N": 1.10,
        "Cl": 1.99,
        "F": 1.42,
        "H": 0.74
    }

    def __init__(
        self,
        api_key: str,
        target_structures: dict,
        ise: str = "1uh2_co_gaus3_a",
        it_folder: str = "PD_Auto_Calc",
        cluster: str = "raz128",
        max_atoms: int = 80,
        e_hull_cutoff: float = 0.05,
        prefer_small_cells_tol: float = 0.025,
        gas_box_size: float = 12.0,
        scale_region: tuple = (-3, 4),
        n_scale_images: int = 5,
        update_set_dic: dict = None,
        cif_dir: str = "MP_Comp_Phases",
        extra_ref_calcs: dict = None,
    ):
        """
        Initialize the SimanPhaseDiagram workflow manager.

        :param api_key: Materials Project API key (32-character string).
        :param target_structures: Dictionary mapping custom phase labels to SIMAN Structure objects,
                                  e.g., {"Target_Phase": st_obj}.
        :param ise: SIMAN InputSet name used consistently for ALL reference and target calculations.
        :param it_folder: Remote calculation directory name on the HPC cluster.
        :param cluster: Cluster identifier defined in SIMAN header.CLUSTERS.
        :param max_atoms: Maximum number of atoms allowed in primitive cells fetched from MP.
        :param e_hull_cutoff: Energy above hull threshold (eV/atom) for querying candidate phases in MP.
        :param prefer_small_cells_tol: Energy tolerance (eV/atom) within which the polymorph with
                                       the fewest atoms in the primitive cell is chosen over a
                                       slightly lower-energy large supercell (e.g., P, S).
        :param gas_box_size: Cubic simulation box edge length (Angstrom) for diatomic gas dimers.
        :param scale_region: Tuple (min_%, max_%) for SIMAN `uniform_scale` volume optimization.
        :param n_scale_images: Number of volume scaling images for equation-of-state fitting.
        :param update_set_dic: Dictionary of VASP INCAR overrides applied uniformly to all runs.
        :param cif_dir: Local directory path to store downloaded CIF files.
        """
        self.api_key = api_key
        # self.targets = target_structures
        self.targets = {}            # {'Name': Structure} — нужно считать
        self.precalc_targets = {}    # {'Name': Calculation} — уже посчитано в db

        for name, obj in target_structures.items():
            if hasattr(obj, "e0") and hasattr(obj, "end"):
                self.precalc_targets[name] = obj
                print(f"[PD Wrapper] Target '{name}' loaded as pre-calculated DFT object (E0 = {obj.e0:.4f} eV).")
            else:
                self.targets[name] = obj
                print(f"[PD Wrapper] Target '{name}' queued for new DFT calculation in set '{ise}'.")
        self.ise = ise
        self.it_folder = it_folder
        self.cluster = cluster
        self.max_atoms = max_atoms
        self.e_hull_cutoff = e_hull_cutoff
        self.prefer_small_cells_tol = prefer_small_cells_tol
        self.gas_box_size = gas_box_size
        self.scale_region = scale_region
        self.n_scale_images = n_scale_images
        self.update_set_dic = update_set_dic or {"KSPACING": 0.4, "NSW": 150, "ISPIN": 2}
        self.cif_dir = cif_dir

        self.elements = self._detect_elements()
        self.competing_phases = {}

    # def _detect_elements(self) -> list:
    #     """Extract unique chemical element symbols from all provided target structures."""
    #     els = set()
    #     for _, st in self.targets.items():
    #         els.update(st.get_elements())
    #     sorted_els = sorted(list(els))
    #     print(f"[PD Wrapper] Detected chemical system elements: {sorted_els}")
    #     return sorted_els
    def _detect_elements(self) -> list:
        """Extract unique chemical element symbols from all target structures and calculations."""
        els = set()
        for _, st in self.targets.items():
            els.update(st.get_elements())
        for _, calc in self.precalc_targets.items():
            els.update(calc.end.get_elements())
        sorted_els = sorted(list(els))
        print(f"[PD Wrapper] Detected chemical system elements: {sorted_els}")
        return sorted_els

    # def _get_all_subsystems(self) -> list:
    #     """Generate all non-empty chemical subsystem strings (1 to N components)."""
    #     subsystems = []
    #     for r in range(1, len(self.elements) + 1):
    #         for comb in combinations(self.elements, r):
    #             subsystems.append("-".join(sorted(comb)))
    #     return subsystems
    def _get_all_subsystems(self) -> list:
        """Generate unique chemical subsystems separately for each target phase (avoids cross-contaminants like Mg-V)."""
        subsystems = set()
        
        # Собираем наборы элементов для каждой целевой фазы отдельно
        target_element_sets = []
        for _, st in self.targets.items():
            target_element_sets.append(sorted(list(set(st.get_elements()))))
        for _, calc in getattr(self, "precalc_targets", {}).items():
            target_element_sets.append(sorted(list(set(calc.end.get_elements()))))
            
        # Генерируем комбинации только внутри каждой целевой системы
        for el_list in target_element_sets:
            for r in range(1, len(el_list) + 1):
                for comb in combinations(el_list, r):
                    subsystems.add("-".join(sorted(comb)))
                    
        return sorted(list(subsystems))

    def fetch_from_mp(self, force_redownload: bool = False):
        """
        Query Materials Project for stable and experimental phases across all subsystems,
        filter for compact unit cells, save primitive CIFs, and register gas dimers.

        :param force_redownload: If True, re-queries MP even if CIF files already exist in `cif_dir`.
        """
        os.makedirs(self.cif_dir, exist_ok=True)
        existing_cifs = glob.glob(os.path.join(self.cif_dir, "*.cif"))

        if existing_cifs and not force_redownload:
            print(f"[PD Wrapper] Found {len(existing_cifs)} existing CIF files in '{self.cif_dir}'. Skipping MP query.")
        else:
            all_chemsys = self._get_all_subsystems()
            print(f"[PD Wrapper] Querying Materials Project across {len(all_chemsys)} subsystems...")

            with MPRester(self.api_key) as mpr:
                docs = mpr.materials.summary.search(
                    chemsys=all_chemsys,
                    energy_above_hull=(0, self.e_hull_cutoff),
                    fields=[
                        "material_id",
                        "composition",
                        "energy_above_hull",
                        "theoretical",
                        "symmetry",
                        "structure"
                    ]
                )

            # Group candidate entries by reduced chemical formula
            grouped_docs = {}
            for doc in docs:
                is_on_hull = doc.energy_above_hull < 1e-5
                is_experimental = not doc.theoretical
                if not (is_on_hull or is_experimental):
                    continue

                red_formula = doc.composition.reduced_formula
                # Skip solid phases of diatomic gases; they are modeled as isolated dimers
                if red_formula in [f"{g}2" for g in self.GAS_BONDS] or red_formula in self.GAS_BONDS:
                    continue

                prim_st = doc.structure.get_primitive_structure()
                nsites = len(prim_st)
                if nsites > self.max_atoms:
                    continue

                grouped_docs.setdefault(red_formula, []).append((doc, prim_st, nsites))

            # Select one optimal polymorph per reduced formula, favoring smaller cells within tolerance
            saved_count = 0
            for red_formula, candidates in sorted(grouped_docs.items()):
                min_ehull = min(c[0].energy_above_hull for c in candidates)
                close_candidates = [
                    c for c in candidates
                    if (c[0].energy_above_hull - min_ehull) <= self.prefer_small_cells_tol
                ]
                # Sort by (number of sites, energy_above_hull) to pick the most compact low-energy cell
                best_doc, best_prim, best_nsites = sorted(
                    close_candidates, key=lambda x: (x[2], x[0].energy_above_hull)
                )[0]

                spg = best_doc.symmetry.symbol.replace("/", "_")
                exp_tag = "EXP" if not best_doc.theoretical else "THEOR"
                fname = f"{red_formula}_{best_doc.material_id}_{spg}_{exp_tag}.cif"
                best_prim.to(filename=os.path.join(self.cif_dir, fname))
                saved_count += 1
                print(
                    f"  + {red_formula:<16} | {best_doc.material_id:<10} | {spg:<10} | "
                    f"Sites: {best_nsites:<3} | E_hull: {best_doc.energy_above_hull:.4f} eV/atom"
                )

            print(f"[PD Wrapper] Saved {saved_count} compact crystalline phases to '{self.cif_dir}'.")

        # Register crystalline phases from local CIF directory
        # self.competing_phases.clear()
        # for filepath in sorted(glob.glob(os.path.join(self.cif_dir, "*.cif"))):
        #     parts = os.path.basename(filepath).replace(".cif", "").split("_")
        #     formula, mp_id = parts[0], parts[1]
        #     # clean_name = f"{formula}.{mp_id.replace('-', '')}"
        #     clean_name = f"{formula}.{mp_id}"
        #     self.competing_phases[clean_name] = {
        #         "formula": formula,
        #         "mp_id": mp_id,
        #         "filepath": filepath,
        #         "is_gas": False
        #     }
        # Register crystalline phases from local CIF directory
        self.competing_phases.clear()
        allowed_subsystems = set(self._get_all_subsystems())

        for filepath in sorted(glob.glob(os.path.join(self.cif_dir, "*.cif"))):
            parts = os.path.basename(filepath).replace(".cif", "").split("_")
            formula, mp_id, *_ = parts

            # Проверяем, что фаза принадлежит хотя бы одной из целевых подсистем (исключает Mg-V)
            comp_chemsys = "-".join(sorted([str(el) for el in Composition(formula).elements]))
            if comp_chemsys not in allowed_subsystems:
                continue

            # Убираем круглые скобки, чтобы bash на кластере не падал при запуске
            safe_formula = formula.replace("(", "_").replace(")", "")
            clean_name = f"{safe_formula}.{mp_id}"

            self.competing_phases[clean_name] = {
                "formula": formula,
                "mp_id": mp_id,
                "filepath": filepath,
                "is_gas": False
            }

        # Register diatomic gas dimers for applicable elements in the system
        for el in self.elements:
            if el in self.GAS_BONDS:
                gas_name = f"{el}2.dimer"
                self.competing_phases[gas_name] = {
                    "formula": f"{el}2",
                    "mp_id": "Gas Dimer",
                    "filepath": None,
                    "is_gas": True,
                    "element": el
                }
                print(f"  + {gas_name:<16} | Auto-generated dimer in {self.gas_box_size} A cubic box")

    def _build_gas_dimer(self, element: str) -> Structure:
        """Construct a SIMAN Structure containing a diatomic gas molecule centered in a cubic box."""
        bond = self.GAS_BONDS[element]
        L = self.gas_box_size
        st = Structure()
        st.name = f"{element}2_dimer"
        st.natom = 0
        st.ntypat = 0
        st.znucl = []
        st.nznucl = []
        st.typat = []
        st.rprimd = [
            np.array([L, 0.0, 0.0]),
            np.array([0.0, L, 0.0]),
            np.array([0.0, 0.0, L])
        ]
        c = L / 2.0
        st = st.add_atoms(
            [[c - bond / 2.0, c, c], [c + bond / 2.0, c, c]],
            element=element
        )
        return st


    def _is_done(self, key: tuple, force: bool = False) -> bool:
        """Check if a calculation with the given db key already has a converged energy e0."""
        if force:
            return False
        try:
            calc = db[key]
        except KeyError:
            return False
        return calc is not None and getattr(calc, "e0", None) is not None


    def run_calculations(self, run_mode: int = 1, run_targets: bool = True, force: bool = False):
        """
        Submit DFT calculations via SIMAN add() using a unified parameter set.
        Skips phases that already have a converged energy `e0` in `db` unless `force=True`.

        :param run_mode: SIMAN run flag (0 = generate inputs only, 1 = test/local run, 2 = submit to cluster).
        :param run_targets: Whether to also submit the target structures in self.targets.
        :param force: If True, recreates and resubmits all calculations even if already finished.
        """
        if not self.competing_phases:
            self.fetch_from_mp()

        # 1. Submit reference crystalline phases and gas dimers
        for name, info in self.competing_phases.items():
            if info["is_gas"]:
                if self._is_done((name, self.ise, 1), force=force):
                    print(f"[Skip] {name} already calculated in db.")
                    continue
                st_gas = self._build_gas_dimer(info["element"])
                gas_params = dict(self.update_set_dic)
                gas_params["ISPIN"] = 2
                add(
                    name,
                    self.ise,
                    1,
                    input_st=st_gas,
                    it_folder=self.it_folder,
                    cluster=self.cluster,
                    run=run_mode,
                    params={"update_set_dic": gas_params}
                )
            else:
                if self._is_done((f"{name}.su", self.ise, 100), force=force):
                    print(f"[Skip] {name}.su (ver 100) already calculated in db.")
                    continue
                st = smart_structure_read(info["filepath"])
                add(
                    name,
                    self.ise,
                    1,
                    input_st=st,
                    calc_method="uniform_scale",
                    scale_region=self.scale_region,
                    n_scale_images=self.n_scale_images,
                    it_folder=self.it_folder,
                    cluster=self.cluster,
                    run=run_mode,
                    params={"update_set_dic": self.update_set_dic}
                )

        # 2. Submit target structures with identical settings
        if run_targets:
            for t_name, t_st in self.targets.items():
                if self._is_done((f"{t_name}.su", self.ise, 100), force=force):
                    print(f"[Skip] Target {t_name}.su (ver 100) already calculated in db.")
                    continue
                add(
                    t_name,
                    self.ise,
                    1,
                    input_st=t_st,
                    calc_method="uniform_scale",
                    scale_region=self.scale_region,
                    n_scale_images=self.n_scale_images,
                    it_folder=self.it_folder,
                    cluster=self.cluster,
                    run=run_mode,
                    params={"update_set_dic": self.update_set_dic}
                )


    def read_results(self, up: str = "up2", check_job: int = 0, force: bool = False):
        """
        Fetch output files from the cluster via SIMAN res() and fit equilibrium volumes.
        Checks version 1 first; skips remaining images (2..N, 100) if version 1 is not finished.
        """
        if not self.competing_phases:
            self.fetch_from_mp()

        all_images = list(range(1, self.n_scale_images + 1)) + list((100,))
        first_img = list((100,))

        def _read_scaled_phase(base_name: str):
            # 1. Если версия 100 уже посчитана — пропускаем полностью
            if self._is_done((f"{base_name}.su", self.ise, 100), force=force):
                print(f"[Skip] {base_name}.su (ver 100) already has e0 in db.")
                return

            # 2. Сначала проверяем/скачиваем только 1-ю точку (ver = 1)
            res(f"{base_name}.su", self.ise, first_img, up=up, check_job=check_job)

            # 3. Если 1-я точка ещё не завершилась (нет e0) — дальше не идем
            if not self._is_done((f"{base_name}.su", self.ise, 1), force=False):
                print(f"[Wait] {base_name}.su (ver 1) is not finished yet — skipping versions 2..100.")
                return

            # 4. Если 1-я точка готова — скачиваем остальные и строим фит (ver = 100)
            res(f"{base_name}.su", self.ise, all_images, up=up, analys_type="fit_a", check_job=check_job)

        # Читаем конкурирующие фазы и газы
        for name, info in self.competing_phases.items():
            if info["is_gas"]:
                if self._is_done((name, self.ise, 1), force=force):
                    print(f"[Skip] {name} already has e0 in db.")
                    continue
                res(name, self.ise, first_img, up=up, check_job=check_job)
            else:
                _read_scaled_phase(name)

        # Читаем целевые фазы (если они не были переданы как уже готовые)
        for t_name in self.targets:
            _read_scaled_phase(t_name)



    def build_phase_diagram(self, export_csv: str = "phase_diagram_summary.csv") -> pd.DataFrame:
        entries = []
        meta_map = {}

        def _try_add_entry(label, calc_or_key, source, is_target):
            """Safely extracts energy and composition, skipping unfinished calculations with a warning."""
            try:
                calc = db[calc_or_key] if isinstance(calc_or_key, tuple) else calc_or_key
            except KeyError:
                print(f"[Warning] Calculation {calc_or_key} ({label}) not found in db — skipping.")
                return

            if calc is None or getattr(calc, "e0", None) is None or getattr(calc, "end", None) is None:
                print(f"[Warning] Calculation '{label}' is incomplete (missing e0 or end structure) — skipping.")
                return

            try:
                comp = calc.end.convert2pymatgen().composition
                entry = ComputedEntry(composition=comp, energy=calc.e0)
                entry.data["label"] = label
                entry.data["source"] = source
                entry.data["is_target"] = is_target
                entries.append(entry)
                meta_map[label] = calc
            except Exception as exc:
                print(f"[Warning] Failed to parse '{label}' ({exc}) — skipping.")

        # 1. Gather converged reference phases from MP
        for name, info in self.competing_phases.items():
            key = (name, self.ise, 1) if info["is_gas"] else (f"{name}.su", self.ise, 100)
            _try_add_entry(name, key, info["mp_id"], is_target=False)

        # 1b. Gather manually provided reference calculations
        # for ref_name, calc in self.extra_ref_calcs.items():
        for ref_name, calc in getattr(self, "extra_ref_calcs", {}).items():
            _try_add_entry(ref_name, calc, f"Custom Ref", is_target=False)

        # 2. Gather target phases (both newly calculated and pre-calculated)
        for t_name in self.targets:
            _try_add_entry(t_name, (f"{t_name}.su", self.ise, 100), "Target DFT", is_target=True)

        for t_name, calc in self.precalc_targets.items():
            _try_add_entry(t_name, calc, "Pre-calc DFT", is_target=True)

        if not entries:
            raise RuntimeError("No valid DFT entries found in database. Check your calculations.")

        # 3. Build convex hull and compute stability metrics
        present_elements = set()
        for e in entries:
            if e.is_element:
                present_elements.add(str(e.composition.elements[0]))

        missing_elements = sorted(list(set(self.elements) - present_elements))
        if missing_elements:
            raise RuntimeError(
                f"Не хватает посчитанных чистых элементов для построения оболочки: {missing_elements}. "
                f"Дождитесь завершения расчётов на кластере и выполните read_results(up='up2')."
            )

        pd_obj = PhaseDiagram(entries)
        rows = []

        for entry in entries:
            label = entry.data["label"]
            calc = meta_map[label]
            red_comp, factor = entry.composition.get_reduced_composition_and_factor()
            e_hull = pd_obj.get_e_above_hull(entry)
            is_stable = np.isclose(e_hull, 0.0, atol=1e-4)

            try:
                spg_info = calc.end.sg(silent=1)
                spg = spg_info[0] if isinstance(spg_info, (list, tuple)) else str(spg_info)
            except Exception:
                spg = "N/A"

            if not is_stable:
                decomp = pd_obj.get_decomposition(entry.composition)
                rxn = " + ".join(
                    f"{coeff:.3f}*{d_ent.data.get('label', d_ent.composition.reduced_formula)}"
                    for d_ent, coeff in decomp.items()
                )
            else:
                rxn = "--- (Stable)"

            rows.append({
                "Type": "TARGET" if entry.data["is_target"] else "Ref",
                "Name": label,
                "Formula": red_comp.reduced_formula,
                "SpaceGroup": spg,
                "Source": entry.data["source"],
                "E (eV/f.u.)": round(entry.energy / factor, 4),
                "E (eV/atom)": round(entry.energy_per_atom, 4),
                "E_hull (meV/atom)": round(e_hull * 1000.0, 2),
                "Status": "STABLE" if is_stable else "UNSTABLE",
                "Decomposition": rxn
            })

        df = pd.DataFrame(rows)
        df = df.sort_values(by=["Type", "E_hull (meV/atom)"], ascending=[False, True]).reset_index(drop=True)

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1400)
        print("\n=== THERMODYNAMIC STABILITY & DECOMPOSITION SUMMARY ===")
        print(df.to_string(index=False))

        if export_csv:
            df.to_csv(export_csv, index=False, encoding="utf-8-sig")
            print(f"\nSummary table exported to: {export_csv}")

        return df



# ==============================================================================


# USAGE EXAMPLES


# ==============================================================================

# if name == "main":
    # --------------------------------------------------------------------------
    # Example 1: Comparing sodiated NASICON anodes
    #            Na4NbV(PO4)3 vs. Na3.5Mg0.5Nb1.5(PO4)3
    # --------------------------------------------------------------------------
    # Load lowest-energy relaxed structures from previous configuration screening
    # st_v_target = db["Na4VNbPO4.4.su", "4uh2_co_gaus", 100].end
    # st_mg_target = db["Na21Mg3Nb9PO4.0.su", "4uh2_co_gaus", 100].end

    # Initialize the wrapper with both target phases.
    # The wrapper automatically detects the 6-component system: ['Mg', 'Na', 'Nb', 'O', 'P', 'V']
    # pd_nasicon = SimanPhaseDiagram(
    # api_key="YOUR_32_CHAR_MP_API_KEY",
    # target_structures={
    #                     "Na4NbV_PO4": st_v_target,
    #                     "Na3.5Mg0.5Nb1.5_PO4": st_mg_target
    #                     },
    # ise="1uh2_co_gaus3_a",          # Consistent VASP set for all runs
    # it_folder="NASICON_Stability",
    # cluster="raz128",
    # max_atoms=80,                   # Exclude supercells larger than 80 atoms
    # e_hull_cutoff=0.05,             # Search MP phases within 50 meV/atom of the hull
    # prefer_small_cells_tol=0.025,   # Prefer compact cells (e.g., 4-atom P instead of large polymorphs)
    # scale_region=(-3, 4),
    # n_scale_images=5,
    # update_set_dic={"KSPACING": 0.4, "NSW": 150, "ISPIN": 2},
    # cif_dir="MP_NASICON_Phases"
    # )

    # Step 1: Query MP and download compact reference structures (run once)
    # pd_nasicon.fetch_from_mp(force_redownload=False)

    # Step 2: Dry run (run_mode=0) to verify POSCAR/INCAR generation, then submit (run_mode=2)
    # pd_nasicon.run_calculations(run_mode=0, run_targets=True)

    # pd_nasicon.run_calculations(run_mode=2, run_targets=True)
    # Step 3: Once cluster jobs finish, fetch outputs and fit equilibrium volumes (version 100)
    # pd_nasicon.read_results(up="up2", check_job=0)
    # Step 4: Construct the convex hull and inspect decomposition pathways
    # df_summary = pd_nasicon.build_phase_diagram(export_csv="nasicon_pd_results.csv")





    # --------------------------------------------------------------------------
    # Example 2: Quick stability check of a single structure read from a local CIF/POSCAR
    # --------------------------------------------------------------------------
    # st_custom = smart_structure_read("path/to/my_candidate.cif")
    # pd_single = SimanPhaseDiagram(
    #     api_key="YOUR_32_CHAR_MP_API_KEY",
    #     target_structures={"Candidate_Phase": st_custom},
    #     ise="1uh2_co_gaus3_a",
    #     it_folder="Candidate_PD",
    #     cluster="raz128"
    # )
    # pd_single.fetch_from_mp()
    # pd_single.run_calculations(run_mode=2)
    # pd_single.read_results(up="up2")
    # df_single = pd_single.build_phase_diagram(export_csv="candidate_stability.csv")