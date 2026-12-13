"""Run every step in order: python -m src.pipeline"""
from src import etl, generate_data, model

if __name__ == "__main__":
    print("1/3 Generating simulated ledger...")
    generate_data.main()
    print("\n2/3 Cleaning and loading into SQLite...")
    etl.main()
    print("\n3/3 Training the late-payment model and scoring open invoices...")
    model.main()
