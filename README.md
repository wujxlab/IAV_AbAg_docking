# IAV_AbAg_docking
Data and scripts used in the study: *Modeling Antibody Interactions with Hemagglutinin and Neuraminidase Proteins of Influenza A Virus: Comprehensive Insights from Docking and AlphaFold3*

## Data
The full datasets can be found here: https://zenodo.org/records/20579972 (DOI: 10.5281/zenodo.20579971)  
### S156
The S156 contains the DockQ scores of the seven docking methods (ClusPro, HADDOCK, HDock, ZDOCK, and GeoDock). AbAg_infor_156.csv contains the information table of antigen chains, heavy chains, and light chains for 156 influenza A virus antigen-antibody complexes.
### S53
The S53 contains the structures, confidence scores, and DockQ scores of 53 influenza A antibodies modeled by AlphaFold3以及和其他3种工具的HDOCK. The AlphaFold3_DockQ.txt file contains the DockQ scores of the 53 antibodies.
### S69
The S69 contains the AlphaFold3 confidence scores and predicted antigen-antibody complexes structures for 8 influenza A antibody and 5 Chikungunya antibody.

## Requirements
```bash
biopython
pandas
numpy
scipy
json
igfold
pyrosetta
DockQ
ImmuneBuilder
```

## Scripts
```bash
metric_ZDOCK_ZRANK_DLAB.py
```
Scripts for calculating the success rates of docking methods (e.g., ZDOCK, ZRANK, DLAB).
```bash
run_DockQ.py
```
The script evaluates DockQ scores of antibody-antigen docking models.
```bash
run_ABodyBuilder2.py
```
Scripts for batch antibody structure prediction using ABodyBuilder2.
```bash
run_IgFold.py
```
Scripts for batch antibody structure prediction using IgFold.
```bash
stat_AlphaFold3_summary_confidences_json.py
```
The script recursively searches for AlphaFold3 summary confidence json files, extracts iptm, ptm, and pae, and calculates the average PAE between the antibody and antigen chains.

