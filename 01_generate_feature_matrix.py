import os
import pandas as pd
from Bio import SeqIO

RTAB_FILE = './data/raw/gene_presence_absence.Rtab'
FASTA_FILE = './data/raw/pan_genome_reference.fa'
OUTPUT_FEATHER = './data/processed/feature_matrix.feather'
OUTPUT_CSV = './data/processed/feature_matrix.csv'

UPPER_FREQUENCY_THRESHOLD = 0.95
LOWER_FREQUENCY_THRESHOLD = 0.01

def process_and_save_matrix(raw_df: pd.DataFrame, valid_genes: set) -> None:
    genes_to_keep = sorted(list(valid_genes.intersection(raw_df.index)))
    df_qc = raw_df.loc[genes_to_keep]

    frequencies = df_qc.sum(axis=1) / df_qc.shape[1]
    final_genes = frequencies[
        (frequencies >= LOWER_FREQUENCY_THRESHOLD) & 
        (frequencies < UPPER_FREQUENCY_THRESHOLD)
    ].index
    
    feature_matrix = df_qc.loc[final_genes].T
    feature_matrix.index.name = None
    feature_matrix.columns.name = None
    
    try:
        feature_matrix.index = ['_'.join(str(s).split('_')[:2]) for s in feature_matrix.index]
    except Exception:
        pass 
        
    feature_matrix = feature_matrix.reset_index().rename(columns={'index': 'Sample_ID'})

    os.makedirs(os.path.dirname(OUTPUT_FEATHER), exist_ok=True)
    feature_matrix.to_feather(OUTPUT_FEATHER)
    feature_matrix.to_csv(OUTPUT_CSV, index=False)
    
    print(f"Feature matrix saved. Shape: {feature_matrix.shape}")

def main():
    if not (os.path.exists(RTAB_FILE) and os.path.exists(FASTA_FILE)):
        raise FileNotFoundError("Input files missing.")

    raw_df = pd.read_csv(RTAB_FILE, sep='\t', index_col=0)
    valid_genes = {rec.id for rec in SeqIO.parse(FASTA_FILE, "fasta")}
    
    process_and_save_matrix(raw_df, valid_genes)


if __name__ == "__main__":
    main()