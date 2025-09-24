
import argparse
from src.pipelines.create_bio import run as run_bio
from src.pipelines.bert_pipeline import run as run_bert
from src.pipelines.build_graphs import run as run_graphs
from src.pipelines.tgnn_pipeline import run as run_tgnn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=[
        "auto","book","camera","job","movie","nbaplayer","restaurant","university"
    ])
    args = ap.parse_args()
    run_bio(args.domain)
    run_bert(args.domain)
    run_graphs(args.domain)
    run_tgnn(args.domain)

if __name__ == "__main__":
    main()
