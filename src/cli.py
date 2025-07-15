# CLI commands using click
import click
from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.evaluation.evaluator import ReportEvaluator

@click.group()
def cli():
    """Medical Report Analysis CLI"""
    pass

@cli.command()
def preprocess():
    """Preprocess the raw data."""
    data = DataLoader.load_rexval_reports()
    preprocessor = DataPreprocessor(data)
    preprocessor.process_reports()
    click.echo("Preprocessing complete!")

@cli.command()
def evaluate():
    """Run the evaluation pipeline."""
    # Example implementation – adjust as needed
    evaluator = ReportEvaluator()
    evaluator.run_evaluation()
    click.echo("Evaluation complete!")

if __name__ == "__main__":
    cli()