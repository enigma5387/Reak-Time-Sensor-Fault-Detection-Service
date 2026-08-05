import sys
from sensor.pipeline.training_pipeline import TrainPipeline
from sensor.logger import logging

if __name__ == "__main__":
    try:
        logging.info("Starting Sensor Fault Detection Training Pipeline...")
        pipeline = TrainPipeline()
        results = pipeline.run_pipeline()
        print("\n" + "="*50)
        print("[SUCCESS] TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"F1 Score:  {results['f1_score']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print("="*50 + "\n")
    except Exception as e:
        print(f"[ERROR] Error during pipeline execution: {e}")
        logging.exception(e)
