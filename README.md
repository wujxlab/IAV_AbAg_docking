# IAV_AbAg_docking
Data and scripts used in the study: *Modeling Antibody Interactions with Hemagglutinin and Neuraminidase Proteins of Influenza A Virus: Insights into Applicability of Docking and AlphaFold3*

## Data
The full datasets can be found here
### S156
The S156 file contains DockQ scores from seven docking methods (ClusPro, HADDOCK, HDock, ZDOCK, and GeoDock), as well as confidence scores and DockQ scores from AlphaFold3. AbAg_infor_156.csv is an information table that records the antigen chain, heavy chain, and light chain information for 156 influenza A virus antigen-antibody complexes.
### S53
The S53 file contains the confidence scores and DockQ scores for 53 influenza A virus antibody models built by AlphaFold3, together with results from three additional tools including HDOCK.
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
```bash
antibody_fv_structure_benchmark.py
```
This script calculates the RMSD and TM-score for CDRs, framework regions, and the Fv structure. 

