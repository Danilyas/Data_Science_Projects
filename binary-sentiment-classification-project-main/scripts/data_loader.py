import os
import requests
import zipfile
import io

DATA_CONFIG = {
    "train": {
        "url": "https://static.cdn.epam.com/uploads/583f9e4a37492715074c531dbd5abad2/ds/final_project_train_dataset.zip",
        "target_name": "train.csv"
    },
    "inference": {
        "url": "https://static.cdn.epam.com/uploads/583f9e4a37492715074c531dbd5abad2/ds/final_project_inference_dataset.zip",
        "target_name": "inference.csv"
    }
}
# ---------------------------------------------------------------------------

def download_and_extract(url, extract_to, target_filename):
    print(f"Downloading from {url}...")
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            csv_files = [f for f in z.namelist() if f.endswith('.csv')]
            
            if not csv_files:
                raise ValueError(f"No CSV file found in the zip from {url}")
            
            source_filename = csv_files[0]
            print(f"Found {source_filename} inside zip.")

            z.extract(source_filename, extract_to)

            extracted_path = os.path.join(extract_to, source_filename)
            final_path = os.path.join(extract_to, target_filename)
            
            if extracted_path != final_path:
                if os.path.exists(final_path):
                    os.remove(final_path) 
                os.rename(extracted_path, final_path)
                
            print(f"Data saved to: {final_path}")

    except Exception as e:
        print(f"Error processing {url}: {e}")

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    if not os.path.exists(raw_data_dir):
        print(f"Creating directory: {raw_data_dir}")
        os.makedirs(raw_data_dir)

    # 3. Process Train Data
    download_and_extract(DATA_CONFIG["train"]["url"], raw_data_dir, DATA_CONFIG["train"]["target_name"])

    # 4. Process Inference Data
    print("\n--- Processing Inference Data ---")
    download_and_extract(DATA_CONFIG["inference"]["url"], raw_data_dir, DATA_CONFIG["inference"]["target_name"])

if __name__ == "__main__":
    main()