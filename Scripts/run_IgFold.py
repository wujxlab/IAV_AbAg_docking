import os
import csv
from igfold import IgFoldRunner
from igfold.refine.pyrosetta_ref import init_pyrosetta

init_pyrosetta()

if __name__ == "__main__":

    abs_seq_info = "AbAg_infor_156.csv"
    output_dir = "/path/to/output files/"

    with open(abs_seq_info) as f:
        textfile=csv.reader(f)
        for row in textfile:
            pred_pdb = row[0]
            print(pred_pdb)
            pred_pdb = output_dir + pred_pdb + ".pdb"
            sequences = {
                "H": row[1].upper(),
                "L": row[2].upper() }
            igfold = IgFoldRunner()
            igfold.fold(
                pred_pdb, # Output PDB file
                sequences=sequences, # Antibody sequences
                do_refine=True, # Refine the antibody structure with PyRosetta
                do_renum=False)# Renumber predicted antibody structure (Chothia)
            print("end")
         
