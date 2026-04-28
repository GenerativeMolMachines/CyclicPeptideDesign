"""Utilities for processing peptide fragment XYZ files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class FragmentProcessor:
    """Process peptide XYZ files and build a fragment distance dataset."""

    AA3_TO_AA1 = {
        "ALA": "A",
        "ARG": "R",
        "ASN": "N",
        "ASP": "D",
        "CYS": "C",
        "GLN": "Q",
        "GLU": "E",
        "GLY": "G",
        "HIS": "H",
        "ILE": "I",
        "LEU": "L",
        "LYS": "K",
        "MET": "M",
        "PHE": "F",
        "PRO": "P",
        "SER": "S",
        "THR": "T",
        "TRP": "W",
        "TYR": "Y",
        "VAL": "V",
    }

    def extract_sequence(self, filename: str) -> Tuple[str, int]:
        """Extract a 1-letter peptide sequence and residue count from filename."""
        stem = Path(filename).stem.upper().strip()
        residues = [part.strip() for part in stem.split("_") if part.strip()]
        if not residues:
            raise ValueError(f"Cannot extract residues from filename: {filename}")

        sequence = []
        for residue in residues:
            try:
                sequence.append(self.AA3_TO_AA1[residue])
            except KeyError as error:
                raise ValueError(f"Unknown 3-letter residue code: {residue}") from error

        return "".join(sequence), len(sequence)

    def parse_xyz(self, file_path: str) -> List[Dict[str, object]]:
        """Parse all XYZ conformations using a block-based approach.

        Expected block layout:
        1) atom count line
        2) energy line
        3) atom_count coordinate lines
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            raise ValueError(f"File is empty: {file_path}")

        conformations: List[Dict[str, object]] = []

        cursor = 0
        total_lines = len(lines)
        while cursor < total_lines:
            try:
                atom_count = int(lines[cursor])
            except ValueError as error:
                raise ValueError(
                    f"Malformed atom count at line {cursor + 1} in {file_path}"
                ) from error
            if atom_count <= 0:
                raise ValueError(f"Atom count must be positive in {file_path}")

            energy_line_idx = cursor + 1
            if energy_line_idx >= total_lines:
                raise ValueError(f"Missing energy line after atom count in {file_path}")
            try:
                energy = float(lines[energy_line_idx].split()[0])
            except ValueError as error:
                raise ValueError(
                    f"Malformed energy at line {energy_line_idx + 1} in {file_path}"
                ) from error

            atom_start = cursor + 2
            atom_end = atom_start + atom_count
            atom_lines = lines[atom_start:atom_end]
            if len(atom_lines) != atom_count:
                raise ValueError(
                    f"Unexpected end of file while reading atoms in {file_path}"
                )

            atoms: List[str] = []
            coords: List[List[float]] = []
            for line_number, atom_line in enumerate(atom_lines, start=atom_start + 1):
                parts = atom_line.split()
                if len(parts) < 4:
                    raise ValueError(
                        f"Malformed atom line at {line_number} in {file_path}: {atom_line}"
                    )
                atom_type = parts[0]
                try:
                    xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
                except ValueError as error:
                    raise ValueError(
                        f"Invalid coordinates at line {line_number} in {file_path}"
                    ) from error

                atoms.append(atom_type)
                coords.append(xyz)

            conformations.append({"energy": energy, "atoms": atoms, "coords": coords})
            cursor = atom_end

        if not conformations:
            raise ValueError(f"No conformations parsed from file: {file_path}")

        for conformation in conformations:
            conformation["coords"] = np.asarray(conformation["coords"], dtype=float)

        return conformations

    def select_lowest_energy(self, conformations: List[Dict[str, object]]) -> Dict[str, object]:
        """Return conformation with the minimum energy value."""
        if not conformations:
            raise ValueError("Conformation list is empty.")

        return min(conformations, key=lambda conf: float(conf["energy"]))

    def compute_distance(self, conformation: Dict[str, object]) -> float:
        """Compute end-to-end distance using only heavy atoms."""
        atoms = conformation["atoms"]
        coords = conformation["coords"]
        if not isinstance(coords, np.ndarray):
            coords = np.asarray(coords, dtype=float)

        heavy_indices = [
            idx for idx, atom in enumerate(atoms) if atom.strip().upper() != "H"
        ]
        if len(heavy_indices) < 2:
            raise ValueError("Need at least two heavy atoms to compute distance.")

        first_point = coords[heavy_indices[0]]
        last_point = coords[heavy_indices[-1]]
        return float(np.linalg.norm(last_point - first_point))

    def process_file(self, file_path: str) -> Dict[str, object]:
        """Process one XYZ file and return a fragment record."""
        filename = Path(file_path).name
        sequence, length = self.extract_sequence(filename)
        conformations = self.parse_xyz(file_path)
        best_conformation = self.select_lowest_energy(conformations)
        distance = self.compute_distance(best_conformation)

        return {
            "id": filename,
            "sequence": sequence,
            "length": length,
            "distance": distance,
        }

    def process_directory(self, folder_path: str) -> List[Dict[str, object]]:
        """Process all XYZ files in a directory and return fragment records."""
        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            raise NotADirectoryError(f"Directory not found: {folder_path}")

        records: List[Dict[str, object]] = []
        for xyz_path in sorted(folder.glob("*.xyz")):
            try:
                records.append(self.process_file(str(xyz_path)))
            except ValueError as error:
                print(f"Skipping {xyz_path.name}: {error}")

        return records

    def to_dataframe(self, records: List[Dict[str, object]]) -> pd.DataFrame:
        """Convert fragment records into a pandas DataFrame."""
        return pd.DataFrame.from_records(
            records, columns=["id", "sequence", "length", "distance"]
        )

    def save_dataset(self, records: List[Dict[str, object]], output_path: str) -> None:
        """Save records as CSV or Parquet based on output file extension."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        dataframe = self.to_dataframe(records)

        if output.suffix.lower() == ".parquet":
            dataframe.to_parquet(output, index=False)
            return
        dataframe.to_csv(output, index=False)


if __name__ == "__main__":
    processor = FragmentProcessor()
    input_dir = Path("data/xyz_di_tripeptides")
    output_file = Path("data/fragments_dataset.parquet")

    dataset = processor.process_directory(str(input_dir))
    processor.save_dataset(dataset, str(output_file))
    print(f"Saved {len(dataset)} fragments to {output_file}")
