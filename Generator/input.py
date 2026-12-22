from ase.io import read as ase_read
from itertools import groupby
from pathlib import Path


class INCAR:
    def __init__(self, poscarPath='POSCAR', magType='cl'):
        self.poscarPath = Path(poscarPath)
        self.magType = magType.lower()
        self.custom_block = []

        self.species_counts = self._parse_poscar()

    def _parse_poscar(self):
        struct = ase_read(self.poscarPath)
        symbols = struct.get_chemical_symbols()
        # Use groupby to preserve the original block order in POSCAR
        return [(sym, sum(1 for _ in group)) for sym, group in groupby(symbols)]

    def _format_magmom(self, mag_input):
        # 1. Extract magnetic moment settings for each species block
        if isinstance(mag_input, dict):
            values = [mag_input[sym] for sym, _ in self.species_counts]
        else:
            if len(mag_input) != len(self.species_counts):
                raise ValueError(
                    f"The number of magnetic moments ({len(mag_input)}) does not match "
                    f"the number of species in POSCAR ({len(self.species_counts)}): "
                    f"{[s for s, _ in self.species_counts]}"
                )
            values = list(mag_input)

        # 2. Format MAGMOM string based on cl / ncl
        parts = []
        if self.magType == "cl":
            for (sym, count), m in zip(self.species_counts, values):
                if isinstance(m, (list, tuple)):
                    raise ValueError(f"For magType='cl', {sym} must be a single value.")
                parts.append(f"{count}*{m}")

        elif self.magType == "ncl":
            for (sym, count), m in zip(self.species_counts, values):
                if not isinstance(m, (list, tuple)) or len(m) != 3:
                    raise ValueError(f"For magType='ncl', {sym} must be a tuple/list of (mx, my, mz).")
                mx, my, mz = m
                # Use shorthand (3*count)*0 if all components are zero; otherwise expand per atom
                if mx == 0 and my == 0 and mz == 0:
                    parts.append(f"{count * 3}*0")
                else:
                    parts.append(" ".join([f"{mx} {my} {mz}"] * count))
        else:
            raise ValueError(f"Wrong magType: {self.magType} (please use 'cl' or 'ncl')")

        return " ".join(parts)

    def header(self, system):
        block = f"System = {system}\n"
        self.custom_block.append(block)

    def parallel(self, KPAR=1, NCORE=1):
        block = (
            "# Parallelization\n"
            f"  KPAR    = {KPAR}\n"
            f"  NCORE   = {NCORE}\n"
        )
        self.custom_block.append(block)

    def general(self, ICHARGE=2, LWAVE=".FALSE."):
        block = (
            "# General\n"
            f"  ISTART   = {0:<9} # Job: 0-new  1-cont  2-samecut\n"
            f"  ICHARG   = {ICHARGE:<9} # initial charge density: 1-file 2-atom 10-cons 11-DOS\n"
            f"  LWAVE    = {LWAVE:<9} # write WAVECAR\n"
            f"  LORBIT   = {11:<9} # Write DOSCAR and lm-decomposed PROCAR\n"
            f"  LORBMOM  = {'.TRUE.':<9} # Orbital Moment\n"
        )
        self.custom_block.append(block)

    def magnetism(self, mag_input, saxis="0 0 1"):
        magmom_str = self._format_magmom(mag_input)

        if self.magType == "cl":
            block = (
                "# Magnetism\n"
                f"  ISPIN    = {2:<8} # Spin polarize: 1-No 2-Yes\n"
                f"  MAGMOM   = {magmom_str}\n"
            )
        elif self.magType == "ncl":
            block = (
                "# Magnetism\n"
                f"  ISPIN    = {2:<8} # Spin polarize: 1-No 2-Yes\n"
                "  LNONCOLLINEAR = .TRUE.\n"
                f"  SAXIS    = {saxis:<8}\n"
                f"  MAGMOM   = {magmom_str}\n"
            )

        self.custom_block.append(block)

    def precision(self, ALGO="Normal", sigma=0.03):
        block = (
            "# Precision\n"
            f"  ALGO     = {ALGO:<8} # Options: Fast or Normal\n"
            f"  PREC     = {'Accurate':<8} # Options: Normal or Accurate\n"
            f"  ENCUT    = {500:<8} # Kinetic energy cutoff in eV (default = max(ENMAX))\n"
            f"  ISMEAR   = {0:<8} # Partial occupancies for each orbital (check doc to use!)\n"
            f"  SIGMA    = {sigma:<8} # Width of the smearing in eV (0.03~0.05)\n"
        )
        self.custom_block.append(block)

    def scf(self, eSTEP=200, EDIFF="1e-6"):
        block = (
            "# Electronic relaxation (ESC)\n"
            f"  NELM     = {eSTEP:<8} # Max number of ESC steps\n"
            f"  EDIFF    = {EDIFF:<8} # Stopping criteria for ESC in eV (default = 1e-4)\n"
        )
        self.custom_block.append(block)

    def relaxation(self, iSTEP=200, EDIFFG="-1e-2"):
        block = (
            "# Ionic relaxation (ISC)\n"
            f"  NSW      = {iSTEP:<8} # Max number of ISC steps: 0- Single Point\n"
            f"  EDIFFG   = {EDIFFG:<8} # Stopping criteria for ISC (default = EDIFF*10)\n"
            f"  IBRION   = {2:<8} # Ionic relaxation method: 1-RMMDISS 2-CG\n"
            f"  ISIF     = {3:<8} # Stress and relaxation: 2-ions 3-all (default = 2)\n"
        )
        self.custom_block.append(block)

    def stress_tensor_fix(self, ioptcell="1 1 0 1 1 0 0 0 0"):
        block = (
            "# Fixing specific stress tensor element (xx yx zx xy yy zy xz yz zz)\n"
            f"  IOPTCELL = {ioptcell} # 0 for vacuum part\n"
        )
        self.custom_block.append(block)

    def vdw(self):
        block = (
            "# Nonlocal vdW-DF functionals (optB86b-vdW)\n"
            "  GGA      = MK\n"
            "  PARAM1   = 0.1234\n"
            "  PARAM2   = 1.0\n"
            "  AGGAC    = 0.0\n"
            "  LUSE_VDW = .TRUE.\n"
            "  LASPH    = .TRUE.\n"
        )
        self.custom_block.append(block)

    def soc(self):
        block = (
            "#--------------------------------------\n"
            "# Spin-orbit coupling (v2.1)\n"
            "  LSORBIT  = .TRUE.\n"
            "  LMAXMIX  = 4\n"
            "  ISYM     = -1\n"
            "  GGA_COMPAT = .FALSE.\n"
        )
        self.custom_block.append(block)

    def mixer(self, amix=0.2, amix_mag=0.8):
        block = (
            "#--------------------------------------\n"
            "# Mixer\n"
           f"  AMIX     = {amix}\n"
            "  BMIX     = 0.00001\n"
           f"  AMIX_MAG = {amix_mag}\n"
            "  BMIX_MAG = 0.00001\n"
        )
        self.custom_block.append(block)

    def plusU(self, ldaul=None, ldauu=None, ldauj=None):
        species = [sym for sym, _ in self.species_counts]
        n = len(species)

        # Fill default values based on the number of species if not specified
        ldaul = [-1] * n if ldaul is None else ldaul
        ldauu = [0.0] * n if ldauu is None else ldauu
        ldauj = [0.0] * n if ldauj is None else ldauj

        # Map values by species order if a dict is provided (missing species use defaults)
        if isinstance(ldaul, dict):
            ldaul = [ldaul.get(s, -1) for s in species]
        if isinstance(ldauu, dict):
            ldauu = [ldauu.get(s, 0.0) for s in species]
        if isinstance(ldauj, dict):
            ldauj = [ldauj.get(s, 0.0) for s in species]

        ldaul_str = " ".join(f"{v}" for v in ldaul)
        ldauu_str = " ".join(f"{v:.2f}" for v in ldauu)
        ldauj_str = " ".join(f"{v:.2f}" for v in ldauj)

        block = (
            "#--------------------------------------\n"
            "# GGA+U\n"
            "  LDAU      = .TRUE.\n"
            "  LDAUTYPE  = 2\n"
            f"  LDAUL     = {ldaul_str:<11} # -1-no 1-p 2-d 3-f\n"
            f"  LDAUU     = {ldauu_str:<11} # On-site Coulomb interactions (eV)\n"
            f"  LDAUJ     = {ldauj_str:<11} # On-site exchange interactions (eV)\n"
            "  LDAUPRINT = 1\n"
            "  LMAXMIX   = 4           # 2-p 4-d 6-f (default = 2)\n"
        )
        self.custom_block.append(block)

    def clear(self):
        self.custom_block.clear()
        return self

    def write(self, filepath="INCAR"):
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(self.custom_block)
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        print(f"Successfully writing {out_path}")


if __name__ == '__main__':
    # ==========================================
    # Example 1: Collinear (cl) structural relaxation
    # ==========================================
    incar_relax = INCAR(poscarPath="POSCAR", magType="cl")
    incar_relax.header("relax1-templates")
    # -----
    incar_relax.parallel(KPAR=4, NCORE=1)
    # -----
    incar_relax.general(ICHARGE=2, LWAVE=".FALSE.")
    incar_relax.magnetism(
        mag_input=[0.5, 0.5]  # or dict {"Mn": 0.5, "F": 0.5}
    )
    incar_relax.precision(ALGO="Normal", sigma=0.03)
    # -----
    incar_relax.scf(
        eSTEP=200,
        EDIFF="1e-6",
    )
    incar_relax.relaxation(
        iSTEP=200,
        EDIFFG="-1e-2",
    )
    # -----
    incar_relax.stress_tensor_fix("1 1 0 1 1 0 0 0 0")
    incar_relax.vdw()
    # -----
    incar_relax.write("INCAR_relax")

    # ==========================================
    # Example 2: Non-collinear (ncl) + SOC + Mixer + GGA+U (SCF)
    # ==========================================
    incar_soc = INCAR(poscarPath="POSCAR", magType="ncl")
    incar_soc.header("scf-soc-U")
    # -----
    incar_soc.parallel(KPAR=2, NCORE=4)
    # -----
    incar_soc.general(ICHARGE=2, LWAVE=".TRUE.")
    incar_soc.magnetism(
        mag_input=[(0, 0, 0.5), (0, 0, 0.5)],  # or dict {"Mn": (0, 0, 5.0), "F": (0, 0, 0)}
        saxis="0 0 1",
    )
    incar_soc.precision(ALGO="Normal", sigma=0.03)
    # -----
    incar_soc.scf(
        eSTEP=200,
        EDIFF="1e-7",
    )
    # -----
    incar_soc.soc()
    incar_soc.mixer(amix=0.2, amix_mag=0.8)
    incar_soc.plusU(ldaul=(2, -1), ldauu=(4.0, 0.0))
    incar_soc.write("INCAR_soc")