import os,re,csv
from DockQ.DockQ import load_PDB, run_on_all_native_interfaces

def merge_chains(model, chains_to_merge):
    for chain in chains_to_merge[1:]:
        for i, res in enumerate(model[chain]):
            res.id = (chain, res.id[1], res.id[2])
            model[chains_to_merge[0]].add(res)
        model.detach_child(chain)
    model[chains_to_merge[0]].id = "".join(chains_to_merge)
    return model
    

def findAllPDBFile(base):
    for root, ds, fs in os.walk(base):
        for f in fs:
            if re.match(r'.*.pdb', f) and not re.match(r'.*.pdb.bp', f) :              
                fullname = f
                yield fullname
    
if __name__ == "__main__":

    ab_ag_seq_info = "AbAg_infor_156.csv" ##
    ref_dir = "/path/to/native structures/"
    output_dir = "/path/to/output files/"
    
    
    with open(ab_ag_seq_info) as f:
        textfile=csv.reader(f)
        for row in textfile:
            pdb_id = row[0]
            H_id = row[1]
            L_id = row[2]
            Ag_id = row[3]
            HL_chain = str(H_id)+str(L_id)          
            native = load_PDB(ref_dir+pdb_id+"_"+HL_chain+"_"+str(Ag_id)+".pdb")
            native = merge_chains(native, [str(H_id), str(L_id)])
            model_id = pdb_id+"_"+HL_chain+"_"+pdb_id+"_"+Ag_id
            print(model_id)
            model_dir = "/path/to/docking models/"+model_id+"/"     
            if not (os.path.exists(model_dir) and os.path.isdir(model_dir)): continue
            f = open(output_dir+pdb_id+".txt","w")          

            for i in findAllPDBFile(model_dir):
                   print("model_name:"+i)
                   f.write("model_name:"+i+",")
                   model = load_PDB(model_dir+i) 
                   model = merge_chains(model, [str(H_id), str(L_id)])   
                   # native:model
                   chain_map = {Ag_id:Ag_id, HL_chain:HL_chain}     

                   print(run_on_all_native_interfaces(model, native, chain_map=chain_map) )
                   f.write(','.join(map(str,run_on_all_native_interfaces(model, native, chain_map=chain_map))))
                   f.write("\n")

            f.close()
