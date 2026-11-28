"""Inspect the supplied SCP109 RDS files without loading dense arrays in RAM."""
import argparse
import csv
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "ImmRes_Rfiles.zip"
OUT = ROOT / "data/research_sources/mitochondrial_followup_20261120"
REFERENCE = ROOT / "outputs/qc_reaudit_20261117/mitochondrial_GRCh37_gene_reference.csv"
CELLS = ROOT / "data/GSE115978/GSE115978_cell.annotations.csv.gz"

NAMES = {0:"NULL", 1:"symbol", 2:"pairlist", 9:"string", 10:"logical", 13:"integer",
         14:"double", 15:"complex", 16:"character", 19:"list", 20:"expression",
         24:"raw", 25:"S4", 254:"NULL"}
DTYPES = {10:">i4", 13:">i4", 14:">f8", 15:">c16", 24:"u1"}


@dataclass
class RObject:
    kind: int
    value: object = None
    count: int | None = None
    attrs: dict = field(default_factory=dict)


class XDRReader:
    """Read version 2 XDR structural data and skip the payload of large arrays."""

    def __init__(self, stream):
        self.stream = stream
        self.refs = []

    def read(self, length):
        value = self.stream.read(length)
        if len(value) != length:
            raise EOFError(f"Truncated XDR payload at {self.stream.tell()}")
        return value

    def integer(self):
        return struct.unpack(">i", self.read(4))[0]

    def skip(self, length):
        while length:
            n = min(length, 4 * 1024 * 1024)
            self.read(n)
            length -= n

    def pairlist(self, flags):
        values = {}
        while flags & 255 == 2:
            if flags & 512:
                self.object()
            tag = self.object().value if flags & 1024 else None
            item = self.object()
            values[tag if tag is not None else str(len(values))] = item
            flags = self.integer()
        if flags & 255 not in (0,254):
            raise ValueError(f"Unexpected pairlist tail {flags}")
        return values

    def object(self):
        flags = self.integer()
        kind = flags & 255
        if kind == 255:
            i = flags >> 8 or self.integer()
            return self.refs[i - 1]
        if kind in (0,254):
            return RObject(kind)
        if kind == 2:
            return RObject(kind,self.pairlist(flags))
        if kind == 1:
            item = RObject(kind,self.object().value)
            self.refs.append(item)
            return item
        value = None
        size = None
        if kind == 9:
            length = self.integer()
            if not -1 <= length <= 1_000_000:
                raise ValueError(f"Unexpected string length {length}")
            if length >= 0:
                value = self.read(length).decode("utf8","replace")
        elif kind in DTYPES:
            size = self.integer()
            if size < 0:
                raise ValueError(f"Long vector not supported, size {size}")
            dtype = np.dtype(DTYPES[kind])
            if size <= 100_000:
                value = np.frombuffer(self.read(size * dtype.itemsize),dtype=dtype)
            else:
                self.skip(size * dtype.itemsize)
        elif kind in (16,19,20):
            size = self.integer()
            if not 0 <= size <= 1_000_000:
                raise ValueError(f"Unexpected list length {size}")
            children = [self.object() for _ in range(size)]
            value = [child.value for child in children] if kind == 16 else children
        elif kind != 25:
            raise ValueError(f"Unsupported R type {kind} flags {flags:x} at offset {self.stream.tell()}")
        attrs = self.object().value if flags & 512 else {}
        return RObject(kind,value,size,attrs or {})

    def root(self):
        if self.read(2) != b"X\n" or self.integer() != 2:
            raise ValueError("Expected R serialization version 2 XDR")
        self.read(8)
        obj = self.object()
        if self.stream.read(1):
            raise ValueError("Unexpected trailing RDS data")
        return obj


def value(node, name, default=None):
    item = node.attrs.get(name)
    return item.value if item is not None else default


def gene_key(gene):
    token = gene.upper()
    if token.startswith("ENSG"):
        return token.split(".")[0]
    return re.sub(r"[_.-]", "",token)


def profile(node, expected_cells, mt_keys, path):
    record = {"field":path, "type":NAMES[node.kind], "length":node.count, "attributes":list(node.attrs)}
    if node.kind in (16,9):
        items = node.value if node.kind == 16 else [node.value]
        strings = {item for item in items if item is not None}
        record["first_values"] = [item for item in items[:4]]
        record["unique_strings"] = len(strings)
        record["matching_GEO_cells"] = len(strings & expected_cells)
        record["mitochondrial_gene_matches"] = sorted(item for item in strings if gene_key(item) in mt_keys)
    elif node.kind in DTYPES and node.value is not None and node.kind != 15:
        x = node.value[node.value != -2147483648] if node.kind in (10,13) else node.value
        x = x[np.isfinite(x)]
        if x.size:
            record["range"] = [float(x.min()),float(x.max())]
    dims = value(node,"dim")
    if dims is not None:
        record["shape"] = [int(d) for d in dims]
        assert node.count == np.prod(dims)
        dimnames = value(node,"dimnames",[])
        record["dimension_names"] = [profile(item,expected_cells,mt_keys,f"axis_{i+1}") for i,item in enumerate(dimnames)]
    if "row.names" in node.attrs:
        record["row_names"] = profile(node.attrs["row.names"],expected_cells,mt_keys,"row.names")
    if node.kind in (19,20):
        names = value(node,"names",list(range(node.count)))
        assert len(names) == node.count
        record["fields"] = [profile(child,expected_cells,mt_keys,name) for name,child in zip(names,node.value)]
    elif node.kind == 25:
        record["fields"] = [profile(child,expected_cells,mt_keys,name) for name,child in node.attrs.items()]
    elif node.kind in DTYPES and "names" in node.attrs:
        record["names"] = profile(node.attrs["names"],expected_cells,mt_keys,"names")
    return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("members",nargs="*",default=["scData/Mel.all.data.QC.rds","scData/Mel.all.data.QC_genes.rds"])
    args = cli.parse_args()
    with gzip.open(CELLS,"rt",encoding="utf8",newline="") as f:
        ids = [row["cells"] for row in csv.DictReader(f)]
    assert len(ids)==len(set(ids))==7186
    with REFERENCE.open(encoding="utf-8-sig",newline="") as f:
        genes = list(csv.DictReader(f))
    assert len(genes)==37 and all(g["seq_region_name"]=="MT" for g in genes)
    mt_keys = {gene_key(g[col]) for g in genes for col in ("id","external_name")}
    OUT.mkdir(parents=True,exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        for member in args.members:
            if not member.startswith("scData/") or not member.endswith(".rds"):
                raise ValueError(f"Expected a single-cell RDS member, received {member}")
            with archive.open(member) as rds,gzip.GzipFile(fileobj=rds) as stream:
                node = XDRReader(stream).root()
                bytes_read = stream.tell()
            parsed = profile(node,set(ids),mt_keys,member)
            path = OUT / (Path(member).name + ".structure.json")
            path.write_text(json.dumps({"read_to_end_with_CRC":True,"uncompressed_bytes":bytes_read,"structure":parsed},
                                       ensure_ascii=False,indent=2),encoding="utf8")
            print(member, bytes_read,flush=True)
            for field in parsed.get("fields", [parsed]):
                print(field["field"],field["type"],field["length"],field.get("shape"),
                      field.get("matching_GEO_cells"), field.get("mitochondrial_gene_matches"),
                      [sub["field"] for sub in field.get("fields",[])][:100],flush=True)


if __name__ == "__main__":
    main()
