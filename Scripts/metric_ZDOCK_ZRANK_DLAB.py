import os,csv
import pandas as pd

if __name__ == "__main__":

    ab_ag_seq_info = "AbAg_infor_156.csv"

    evo_index = 'ZDOCK_score' # ZDOCK_score, ZRANK_score, DLAB_re
    evo_metric = 'DockQ'
    threshold = 0.8

    fout = open( evo_metric+"_"+str(threshold)+"_summary_"+evo_index+".csv","w" )
    fout.write("pdbid,top1,top3,top5,top10,top100,top500,n\n")
    
    with open(ab_ag_seq_info) as f:
        textfile=csv.reader(f)
        for row in textfile:
            pdb_id = row[0]
            H_id = row[1]
            L_id = row[2]
            Ag_id = row[3]
            HL_chain = str(H_id)+str(L_id)
            mul_name = pdb_id + "_" + HL_chain + "_" + pdb_id + "_" + Ag_id  # 1eo8_HL_1eo8_A
            print(mul_name)

            input_file4 = "ZDOCK_DockQ/" + pdb_id + ".txt.csv"
            input_file3 = "DLAB_scores/" + mul_name + "/dlab_re_poses_output.txt"
            input_file2 = "ZDOCK_and_ZRANK_scores/" + mul_name + ".out.short.zr.out"
            input_file1 = "ZDOCK_and_ZRANK_scores/" + mul_name + ".out"

            #### ZDOCK
            df1 = pd.read_csv(input_file1, sep='\t', header=None, skiprows=5)
            df1 = df1.head(500)
            df1.insert(0, 'model_name', ['complex.' + str(i+1) for i in range(len(df1))])
            df1 = df1[[ 'model_name', df1.columns[-1]]]
            df1.rename(columns={df1.columns[-1]: 'ZDOCK_score'}, inplace=True)
            
            #### ZRANK
            df2 = pd.read_csv(input_file2, sep='\t', header=None)
            df2.insert(0, 'model_name', ['complex.' + str(i+1) for i in range(len(df2))])
            df2 = df2[[ 'model_name', df2.columns[-1]]]
            df2.rename(columns={df2.columns[-1]: 'ZRANK_score'}, inplace=True)
            
            #### DLAB_re
            df3 = pd.read_csv(input_file3, sep=',', header=None)
            df3.insert(0, 'model_name', ['complex.' + str(i+1) for i in range(len(df3))])
            df3 = df3[[ 'model_name', df3.columns[-1]]]
            df3.rename(columns={df3.columns[-1]: 'DLAB_re'}, inplace=True)
            
            #### DockQ
            df4 = pd.read_csv(input_file4, sep=',', header=0)
            
            #### 合并
            df = df1.merge(df2, on='model_name').merge(df3, on='model_name').merge(df4, on='model_name')
            
            top1_idx = df[evo_index].idxmax()
            top1_dockq = df.loc[top1_idx, 'DockQ']
            count_top1 = 1 if top1_dockq > 0.23 else 0
            
            top3 = df.nlargest(3, evo_index)
            count_top3 = (top3[evo_metric] > threshold).sum()
            
            top5 = df.nlargest(5, evo_index)
            count_top5 = (top5[evo_metric] > threshold).sum()
            
            top10 = df.nlargest(10, evo_index)
            count_top10 = (top10[evo_metric] > threshold).sum()
            
            top100 = df.nlargest(100, evo_index)
            count_top100 = (top100[evo_metric] > threshold).sum()
            
            top500 = df.nlargest(500, evo_index)
            count_top500 = (top500[evo_metric] > threshold).sum()
            
            fout.write(pdb_id+","+str(count_top1)+","+str(count_top3)+","+str(count_top5)+","+str(count_top10)+","+str(count_top100)+","+str(count_top500)+","+str(len(df))+"\n")

    fout.close()
    print("end")
