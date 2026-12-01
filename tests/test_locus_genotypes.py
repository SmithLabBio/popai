"""Tests for the locus-structured genotypes (the input of the network on genotypes):
popai.utils.locus_genotypes, and DataProcessor.empirical_loci for VCF and FASTA data.

Run from the top popai folder:  python -m pytest tests/test_locus_genotypes.py -v
"""
import logging
from collections import OrderedDict

import numpy as np

from popai.process_empirical import DataProcessor
from popai.utils import locus_genotypes
from tests.test_empirical_parser_v2 import fasta_config, vcf_config

logging.disable(logging.INFO)


# ---------------------------------------------------------------- locus_genotypes

def test_genotypes_are_haplotype_pairs_with_missing_data():
    # two individuals (rows 0-1 and 2-3); three SNPs in locus 0
    haplotypes = np.array([[0, 1, 1],
                           [1, 1, -1],
                           [0, 0, 0],
                           [0, 1, 0]])
    result = locus_genotypes(haplotypes, [0, 0, 0], [3, 7, 9], 1)
    np.testing.assert_array_equal(result["genotypes"], [[1, 2, -1], [0, 1, 0]])
    assert result["genotypes"].dtype == np.int8
    np.testing.assert_array_equal(result["snps_per_locus"], [3])
    np.testing.assert_array_equal(result["positions"], [3, 7, 9])


def test_drops_multiallelic_and_invariant_sites():
    haplotypes = np.array([[0, 0, 0, 1],
                           [2, 0, -1, 0],
                           [1, 0, 0, 0],
                           [0, 0, 0, 0]])
    # site 0 has three alleles, sites 1 and 2 have only one: only site 3 is kept
    result = locus_genotypes(haplotypes, [0, 0, 1, 1], [0, 1, 0, 1], 2)
    np.testing.assert_array_equal(result["genotypes"], [[1], [0]])
    np.testing.assert_array_equal(result["snps_per_locus"], [0, 1])   # locus 0 has no SNPs left
    np.testing.assert_array_equal(result["positions"], [1])


def test_sorts_by_locus_and_position_and_keeps_the_first_loci():
    haplotypes = np.array([[1, 0, 1, 1],
                           [0, 1, 0, 0]])
    result = locus_genotypes(haplotypes, [1, 0, 0, 2], [5, 8, 2, 0], 2)
    # locus 2 is dropped; locus 0 (positions 2, 8) comes before locus 1 (position 5)
    np.testing.assert_array_equal(result["genotypes"], [[1, 1, 1]])
    np.testing.assert_array_equal(result["snps_per_locus"], [2, 1])
    np.testing.assert_array_equal(result["positions"], [2, 8, 5])


# ---------------------------------------------------------------- empirical data

def vcf_with_contigs(rows, samples):
    """rows: (contig, position, [genotype per sample])."""
    lines = ["##fileformat=VCFv4.2\n", '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n',
             "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples) + "\n"]
    for contig, position, genotypes in rows:
        lines.append(f"{contig}\t{position}\t.\tA\tC\t.\tPASS\t.\tGT\t" + "\t".join(genotypes) + "\n")
    return lines


def test_vcf_loci_follow_the_contigs():
    populations = OrderedDict([("p1", ["s1", "s2"]), ("p2", ["s3"])])
    rows = [("chrB", 10, ["0/1", "1/1", "0/0"]),
            ("chrB", 4, ["0/0", "0/1", "./."]),
            ("chrA", 1, ["0/1", "0/0", "0/0"]),
            ("chrA", 2, ["0/0", "0/0", "0/0"])]        # invariant: dropped
    config = vcf_config(vcf_with_contigs(rows, ["s1", "s2", "s3"]), populations)
    config["lengths"] = [100, 50]                      # chrB, chrA: the order they first appear
    processor = DataProcessor(config)
    processor.vcf_to_numpy(np.inf)
    loci = processor.empirical_loci()
    np.testing.assert_array_equal(loci["lengths"], [100, 50])
    replicate = loci["replicates"][0]
    # chrB sorted by position (4, then 10), then chrA; positions 0-based; minor allele counted
    np.testing.assert_array_equal(replicate["positions"], [3, 9, 0])
    np.testing.assert_array_equal(replicate["snps_per_locus"], [2, 1])
    np.testing.assert_array_equal(replicate["genotypes"], [[0, 1, 1],
                                                           [1, 2, 0],
                                                           [-1, 0, 0]])

    first = processor.empirical_loci(max_loci=1)
    np.testing.assert_array_equal(first["lengths"], [100])
    np.testing.assert_array_equal(first["replicates"][0]["snps_per_locus"], [2])


def test_vcf_loci_ignore_maxsites():
    populations = OrderedDict([("p1", ["s1"]), ("p2", ["s2"])])
    rows = [("1", position, ["0/1", "0/0"]) for position in range(1, 6)]
    config = vcf_config(vcf_with_contigs(rows, ["s1", "s2"]), populations)
    config["lengths"] = [10]
    processor = DataProcessor(config)
    assert processor.vcf_to_numpy(2).shape == (4, 2)
    assert processor.empirical_loci()["replicates"][0]["genotypes"].shape == (2, 5)


def test_fasta_loci_are_the_alignments(tmp_path):
    # four haplotypes: a and b are one individual, c and d the other
    populations = OrderedDict([("p1", ["a", "b"]), ("p2", ["c", "d"])])
    alignments = [{"a": "ACGT", "b": "ACGA", "c": "TCGA", "d": "ACGT"},
                  {"a": "AT", "b": "AA", "c": "TT", "d": "AN"}]
    config = fasta_config(tmp_path, alignments, populations)
    config["lengths"] = [4, 2]
    processor = DataProcessor(config)
    processor.fasta_to_numpy(np.inf)
    replicate = processor.empirical_loci()["replicates"][0]
    np.testing.assert_array_equal(replicate["snps_per_locus"], [2, 2])
    np.testing.assert_array_equal(replicate["positions"], [0, 3, 0, 1])
    # first alignment, site 0: A A | T A -> T is minor: 0, 1; site 3: T A | A T -> tie, first seen
    # (T) is 0: 1, 1. Second alignment, site 0: A A | T A -> 0, 1; site 1: T A | T N -> A minor: 1, -1
    np.testing.assert_array_equal(replicate["genotypes"], [[0, 1, 0, 1],
                                                           [1, 1, 1, -1]])