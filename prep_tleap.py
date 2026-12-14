from pathlib import Path
import shutil, subprocess

tleap_bin = shutil.which("tleap") or next(Path.home().glob("Miniforge3/envs/*/bin/tleap"), None)
if not tleap_bin:
    raise FileNotFoundError("Executável tleap não encontrado no Miniforge3.")

novas = [
    "folP1_Glu198Asp", "folP1_Lys265Gln", "folP1_Val267Asp",
    "folP1_Ala269Ser", "folP1_Trp270Arg", "folP1_Trp270Leu",
    "folP1_Trp270stop", "folP1_Leu271Gln", "folP1_Cys282Gly",
    "folP1_Asp283Ala",
]

ref_lig = Path("04_dinamica/sistemas_preparados/folP1_Val14Gly_receptor__DDS_dapsona_lig.pdb")
atom_names = [(l[12:16], l[76:78].strip()) for l in ref_lig.read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
prep_dir = Path("04_dinamica/sistemas_preparados")

for var in novas:
    prefix = f"{var}_receptor__DDS_dapsona"
    rec_pdb = prep_dir / f"{var}_receptor.pdb"
    lig_pdb = prep_dir / f"{prefix}_lig.pdb"
    tleap_in = prep_dir / f"tleap_{prefix}.in"
    tleap_log = prep_dir / f"tleap_{prefix}.log"

    subprocess.run(["obabel", f"03_docking/receptores_alinhados/{var}_receptor.pdbqt", "-O", str(rec_pdb)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    heavy, in_m1 = [], False
    for l in Path(f"03_docking/resultados/{prefix}_out.pdbqt").read_text().splitlines():
        if l.startswith("MODEL 1"): in_m1 = True; continue
        if in_m1 and l.startswith("ENDMDL"): break
        if in_m1 and l.startswith(("ATOM", "HETATM")) and l[77:79].strip() != "HD" and not l[12:16].strip().startswith("H"):
            heavy.append(l)

    if len(heavy) != len(atom_names):
        raise RuntimeError(f"{var}: esperado {len(atom_names)} átomos pesados, achado {len(heavy)}")

    lines = [f"HETATM{i:5d} {an:4s} DDS A   1    {rl[30:54]}  1.00  0.00          {el:>2s}" for i, (rl, (an, el)) in enumerate(zip(heavy, atom_names), 1)] + ["END"]
    lig_pdb.write_text("\n".join(lines) + "\n")

    tleap_in.write_text(f"""source leaprc.protein.ff14SB
source leaprc.water.tip3p
source leaprc.gaff2
DDS = loadmol2 ligand/parametrizacao_DDS/DDS.mol2
loadamberparams ligand/parametrizacao_DDS/DDS.frcmod
REC = loadpdb {rec_pdb}
LIG = loadpdb {lig_pdb}
COMPLEX = combine {{REC LIG}}
solvatebox COMPLEX TIP3PBOX 12.0
addions COMPLEX Na+ 0
addions COMPLEX Cl- 0
saveamberparm COMPLEX {prep_dir}/{prefix}_complex.prmtop {prep_dir}/{prefix}_complex.inpcrd
quit
""")
    with tleap_log.open("w") as lf:
        subprocess.run([str(tleap_bin), "-f", str(tleap_in)], stdout=lf, stderr=subprocess.STDOUT, check=True)
    res = [x for x in tleap_log.read_text().splitlines() if "Exiting LEaP:" in x]
    print(f"[OK] {var:18s} -> {res[0] if res else 'concluído'}")
