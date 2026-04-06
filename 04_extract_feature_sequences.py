import os
import logging
import warnings
import pandas as pd
from Bio import SeqIO

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

SHAP_SUMMARY_PATH = 'analysis_outputs/oof_shap_results/OOF_TOP15_features_summary.csv'
RAW_FASTA_PATH = './data/raw/pan_genome_reference.fa'
OUTPUT_DIR = 'analysis_outputs/sequence_extraction'
OUTPUT_FASTA_PATH = os.path.join(OUTPUT_DIR, 'top_predictive_features.fa')

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_target_features(summary_csv_path):
    if not os.path.exists(summary_csv_path):
        raise FileNotFoundError(f"SHAP summary not found: {summary_csv_path}")
        
    df = pd.read_csv(summary_csv_path)
    unique_features = df['feature_name'].unique().tolist()
    logging.info(f"Loaded {len(unique_features)} unique top predictive features.")
    
    return unique_features

def extract_sequences(target_features, fasta_path, output_fasta):
    if not os.path.exists(fasta_path):
        raise FileNotFoundError(f"Reference FASTA not found: {fasta_path}")

    logging.info("Scanning reference FASTA...")
    fasta_records = SeqIO.to_dict(SeqIO.parse(fasta_path, "fasta"))
    
    extracted_records = []
    not_found = []
    
    for feature in target_features:
        if feature in fasta_records:
            extracted_records.append(fasta_records[feature])
        else:
            not_found.append(feature)

    SeqIO.write(extracted_records, output_fasta, "fasta")
    
    logging.info(f"Successfully extracted: {len(extracted_records)} sequences.")
    if not_found:
        logging.warning(f"Missing sequences ({len(not_found)}): {not_found[:5]}...")
        
    logging.info(f"Output saved to: {output_fasta}")
    return extracted_records, not_found

def main():
    logging.info("Starting sequence extraction...")
    target_features = get_target_features(SHAP_SUMMARY_PATH)
    extract_sequences(target_features, RAW_FASTA_PATH, OUTPUT_FASTA_PATH)

if __name__ == '__main__':
    main()