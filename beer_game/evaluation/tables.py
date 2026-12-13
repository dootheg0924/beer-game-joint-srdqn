"""CSV serialization for analysis outputs."""
import csv


def write_rows(path, columns, rows):
    with path.open('w', newline='') as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
