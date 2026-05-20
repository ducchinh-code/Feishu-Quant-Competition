import argparse
import pandas as pd
import os
import sys
import logging

# Change working directory to the project root so relative paths work from anywhere
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# Allow imports from the src/ directory when running as a script
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from features import build_daily_features, load_or_build_lob_features, merge_and_cross_sectional_normalize
from train import run_training_pipeline
from predict import run_inference

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Feishu Quant Trading Pipeline")
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'predict'],
                        help="Pipeline mode: 'train' to train model and validate, 'predict' to generate submission.")
    parser.add_argument('--team_id', type=str, default='T000',
                        help="Your competition team identifier (default: T000).")
    parser.add_argument('--daily_in_sample', type=str, default='data/daily_data_in_sample.parquet',
                        help="Path to daily in-sample parquet.")
    parser.add_argument('--lob_in_sample', type=str, default='data/lob_data_in_sample.parquet',
                        help="Path to LOB in-sample parquet.")
    parser.add_argument('--daily_oos', type=str, default=None,
                        help="Path to daily out-of-sample parquet (required for predict mode).")
    parser.add_argument('--lob_oos', type=str, default=None,
                        help="Path to LOB out-of-sample parquet (required for predict mode).")
    parser.add_argument('--output_dir', type=str, default='.',
                        help="Directory to save the final submission file.")
    
    args = parser.parse_args()
    
    # Verify input file existence
    if not os.path.exists(args.daily_in_sample):
        raise FileNotFoundError(f"Daily in-sample file not found at: {args.daily_in_sample}")
    if not os.path.exists(args.lob_in_sample):
        raise FileNotFoundError(f"LOB in-sample file not found at: {args.lob_in_sample}")
        
    if args.mode == 'train':
        logging.info("=========================================")
        logging.info("RUNNING TRAINING & CROSS-VALIDATION PIPELINE")
        logging.info("=========================================")
        
        # 1. Load Daily OHLCV In-Sample
        daily_in = pd.read_parquet(args.daily_in_sample)
        
        # 2. Get unique trade days
        in_days = sorted(daily_in['trade_day_id'].unique())
        
        # 3. Load or compute daily LOB features
        lob_features_in = load_or_build_lob_features(
            args.lob_in_sample, 
            in_days, 
            'data/lob_features_in_sample.parquet'
        )
        
        # 4. Generate daily features
        daily_features_in = build_daily_features(daily_in)
        
        # 5. Merge and normalize
        features_df, feature_cols = merge_and_cross_sectional_normalize(
            daily_features_in,
            lob_features_in
        )
        
        # 6. Run train & cross-validation search
        best_config, res_df = run_training_pipeline(features_df, feature_cols, daily_in)
        
        logging.info(f"Training completed. Best Config: {best_config}")
        
    elif args.mode == 'predict':
        logging.info("=========================================")
        logging.info("RUNNING INFERENCE & SUBMISSION PIPELINE")
        logging.info("=========================================")
        
        # If OOS paths are provided, use them; otherwise, run mock inference
        if args.daily_oos is not None and not os.path.exists(args.daily_oos):
            raise FileNotFoundError(f"Daily OOS file not found at: {args.daily_oos}")
        if args.lob_oos is not None and not os.path.exists(args.lob_oos):
            raise FileNotFoundError(f"LOB OOS file not found at: {args.lob_oos}")
            
        sub_path = run_inference(
            daily_in_sample_path=args.daily_in_sample,
            lob_in_sample_path=args.lob_in_sample,
            daily_oos_path=args.daily_oos,
            lob_oos_path=args.lob_oos,
            model_path='models/lgb_model.pkl',
            config_path='models/best_config.pkl',
            team_id=args.team_id,
            output_dir=args.output_dir
        )
        
        if sub_path:
            logging.info(f"Submission generated successfully at: {sub_path}")
        else:
            logging.error("Failed to generate submission.")

if __name__ == "__main__":
    main()
