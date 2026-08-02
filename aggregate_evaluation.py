#!/usr/bin/env python3

import argparse
import csv
import json

from evaluation_utils import metric_summary, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--pesq-summary", required=True)
    parser.add_argument("--utmos-summary", required=True)
    parser.add_argument("--visqol-csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.pesq_summary, encoding="utf-8") as stream:
        pesq = json.load(stream)
    with open(args.utmos_summary, encoding="utf-8") as stream:
        utmos = json.load(stream)
    visqol_scores = []
    with open(args.visqol_csv, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            visqol_scores.append(float(row["moslqo"]))

    write_json(
        args.output,
        {
            "dataset": args.name,
            "pesq_wb": pesq["scores"],
            "visqol_speech": metric_summary(visqol_scores),
            "utmos22_strong": utmos["scores"],
        },
    )


if __name__ == "__main__":
    main()
