import py3Dmol

path = "runs/Y6_20000ps_5A/MoleculesPBC/Mol157_Mol170_Lattice0.xyz"
lines = [l for l in open(path) if l.strip()]          # drop the blank last line
xyz_text = f"{len(lines)}\ncomment\n" + "".join(lines)

"y3Dmol expects a standard .xyz file, where the first line is the atom count and the second"
" is a comment line. Your files from gen_dimer_and_mols.py have no header, just the atom lines. "
"So you need to add those two lines before handing the text to py3Dmol."


view = py3Dmol.view(width=600, height=450)
view.addModel(xyz_text, "xyz")
view.setStyle({"stick": {}})
view.zoomTo()
view.show()