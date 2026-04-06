import os
import subprocess
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

INPUT_FASTA = os.path.join('analysis_outputs', 'sequence_extraction', 'top_predictive_features.fa')
OUTPUT_DIR = os.path.join('analysis_outputs', 'amrfinder_annotation')
OUTPUT_TSV = os.path.join(OUTPUT_DIR, 'amrfinder_results.tsv')
ORGANISM = "Escherichia" 

def run_amrfinder(input_fasta, output_tsv, organism):
    if not os.path.isfile(input_fasta):
        raise FileNotFoundError(f"Input FASTA not found: {input_fasta}")

    os.makedirs(os.path.dirname(output_tsv), exist_ok=True)
    
    command = [
        "amrfinder",
        "-n", input_fasta,
        "--plus",
        "-O", organism,
        "-o", output_tsv
    ]
    
    logging.info("Initializing AMRFinderPlus annotation pipeline...")
    logging.info(f"Command execution: {' '.join(command)}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, encoding='utf-8')
        
        if result.stderr:
            for line in result.stderr.strip().split('\n'):
                if line.strip():
                    logging.warning(f"AMRFinderPlus: {line.strip()}")

        elapsed = time.time() - start_time
        logging.info(f"Annotation completed successfully in {elapsed:.2f} seconds.")
        
    except FileNotFoundError:
        raise RuntimeError("'amrfinder' command not found. Ensure NCBI AMRFinderPlus is installed in PATH.")
    except subprocess.CalledProcessError as e:
        logging.error("AMRFinderPlus execution failed.")
        if e.stderr:
            for line in e.stderr.strip().split('\n'):
                logging.error(f"  > {line}")
        raise RuntimeError("AMRFinderPlus process returned a non-zero exit status.")

def validate_results(output_tsv):
    if not os.path.isfile(output_tsv):
        logging.warning(f"Output file missing: {output_tsv}")
        return

    with open(output_tsv, 'r') as f:
        lines = f.readlines()
        
    if len(lines) > 1:
        logging.info(f"Positive hits identified: {len(lines) - 1} features annotated.")
        logging.info(f"Results saved to: {output_tsv}")
    else:
        logging.info("AMRFinderPlus completed, but NO known resistance genes were found.")

def main():
    logging.info("Starting sequence annotation...")
    run_amrfinder(INPUT_FASTA, OUTPUT_TSV, ORGANISM)
    validate_results(OUTPUT_TSV)

if __name__ == "__main__":
    main()