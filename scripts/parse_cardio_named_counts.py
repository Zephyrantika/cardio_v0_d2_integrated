"""Stream official dense R serialization into sparse disk arrays and real names."""
from __future__ import annotations
import gzip
import io
import json
import logging
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from rdata.parser._parser import Parser,DEFAULT_ALTREP_MAP,RObjectType
from rdata.parser._xdr import ParserXDR
from cardio_mechanism_system.modular_pilot import digest_file,save_json
C=json.loads((ROOT/'configs/cardio_cell_identity.json').read_text(encoding='utf8'))
LOGGER=logging.getLogger(__name__)


class StreamXDR(ParserXDR):
    """Delegate R structure parsing; stream long dense numeric data to nonzeros."""
    def __init__(self,stream,folder: Path) -> None:
        Parser.__init__(self,expand_altrep=True,altrep_constructor_dict=DEFAULT_ALTREP_MAP)
        self.file=stream;self.folder=folder;self.large=None

    def _parse_array(self,dtype):
        length=self.parse_int()
        if length==-1:
            hi,lo=self._parse_array_values(np.uint32,2);length=(int(hi)<<32)+int(lo)
        if length<0:raise ValueError('Unsupported negative R array length')
        return self._parse_array_values(dtype,length)

    def _parse_array_values(self,dtype,length):
        dtype=np.dtype(dtype);size=dtype.itemsize
        if length<10000000:
            b=self.file.read(length*size)
            if len(b)!=length*size:raise ValueError('Truncated R numeric array')
            return np.frombuffer(b,dtype=dtype.newbyteorder('>')).astype(dtype,copy=False)
        if dtype!=np.dtype('float64') or self.large is not None:raise ValueError('Expected one large dense REAL matrix')
        count=0;total=0.;maximum=0.;next_progress=0
        with (self.folder/'flat_indices.uint64').open('wb') as indices,(self.folder/'counts.float32').open('wb') as values:
            for start in range(0,length,1048576):
                n=min(1048576,length-start);b=self.file.read(n*size)
                if len(b)!=n*size:raise ValueError('Truncated streamed R matrix')
                x=np.frombuffer(b,dtype='>f8')
                if not np.isfinite(x).all() or (x<0).any() or not np.equal(x,np.floor(x)).all():raise ValueError('Expected finite nonnegative integer counts')
                ix=np.flatnonzero(x);v=x[ix]
                if len(v) and v.max()>2**24:raise ValueError('Counts exceed exact float32 integer range')
                indices.write((ix.astype(np.uint64)+start).tobytes());values.write(v.astype(np.float32).tobytes())
                count+=len(ix);total+=float(v.sum());maximum=max(maximum,float(v.max()) if len(v) else 0)
                if start>=next_progress:
                    LOGGER.info('stream_dense elements=%d/%d nonzero=%d',start+n,length,count);next_progress=start+268435456
        self.large={'elements':length,'nonzero':count,'total_counts':total,'maximum_count':maximum}
        return self.large


def deref(obj):
    while obj.info.type==RObjectType.REF:obj=obj.referenced_object
    return obj


def attributes(obj) -> dict:
    out={};current=obj.attributes
    while current is not None and deref(current).info.type!=RObjectType.NILVALUE:
        current=deref(current);tag=deref(current.tag);name=deref(tag.value).value.decode('utf8')
        out[name]=deref(current.value[0]);current=current.value[1]
    return out


def strings(obj) -> list[str]:
    result=[]
    for item in deref(obj).value:
        value=deref(item).value
        if not isinstance(value,bytes):raise ValueError('Missing string in matrix identities')
        result.append(value.decode('utf8'))
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    p,o,r=[ROOT/C[k] for k in ['processed','output','raw']];folder=p/'counts';folder.mkdir(parents=True,exist_ok=True)
    receipt=o/'count_parse_complete.json'
    if receipt.exists():
        for name,sha in json.loads(receipt.read_text())['outputs'].items():
            if digest_file(Path(name))!=sha:raise ValueError('Parsed counts changed')
        return
    with (r/C['source_file']).open('rb') as original:
        stream=io.BufferedReader(original);depth=0
        while stream.peek(2)[:2]==b'\x1f\x8b':
            stream=io.BufferedReader(gzip.GzipFile(fileobj=stream,mode='rb'));depth+=1
            if depth>3:raise ValueError('Unexpected nested gzip depth')
        if stream.read(2)!=b'X\n':raise ValueError('Expected R XDR serialization')
        parser=StreamXDR(stream,folder);parsed=parser.parse_all();parser.check_complete()
    attrs=attributes(parsed.object)
    dim=np.asarray(attrs['dim'].value,int);nrows,ncols=map(int,dim)
    if len(dim)!=2 or nrows*ncols!=parser.large['elements']:raise ValueError('Declared matrix dimensions disagree with data')
    names=attrs['dimnames'].value;genes=strings(names[0]);cells=strings(names[1])
    if len(genes)!=nrows or len(cells)!=ncols or len(set(genes))!=nrows or len(set(cells))!=ncols:raise ValueError('Invalid real Dimnames')
    paths=[]
    for name,col,data in [('gene_names','source_gene',genes),('cell_names','cell_id',cells)]:
        f=folder/(name+'.parquet');pd.DataFrame({col:data}).to_parquet(f,index=False);paths.append(f)
    nnz=parser.large['nonzero'];flat=np.memmap(folder/'flat_indices.uint64',mode='r',dtype=np.uint64)
    indices=np.memmap(folder/'indices.int32',mode='w+',dtype=np.int32,shape=(nnz,));counts=np.zeros(ncols,dtype=np.int64)
    last=-1
    for start in range(0,nnz,4194304):
        block=flat[start:start+4194304];cols=(block//nrows).astype(np.int64)
        if len(block) and (int(block[0])<=last or not np.all(block[1:]>block[:-1])):raise ValueError('Unsorted source sparse positions')
        if len(block):last=int(block[-1])
        if len(cols) and cols.max()>=ncols:raise ValueError('Sparse position outside actual Dimnames')
        indices[start:start+len(block)]=(block%nrows).astype(np.int32)
        counts+=np.bincount(cols,minlength=ncols)
    indices.flush();ptr=folder/'indptr.npy';np.save(ptr,np.r_[0,np.cumsum(counts,dtype=np.int64)])
    paths +=[folder/n for n in ['indices.int32','counts.float32','flat_indices.uint64','indptr.npy']]
    audit=o/'count_matrix_audit.json';save_json(audit,{'shape_genes_cells':[nrows,ncols],**parser.large,
        'source_storage':'dense_long_REAL_double_gzip','gzip_layers':depth,'full_dense_matrix_materialized':False,
        'canonical_sparse_layout':'CSC_gene_by_cell_equivalent_CSR_cell_by_gene','real_cell_names':True,
        'source_rows':nrows*ncols,'output_nonzero_rows':nnz,'removed_zero_entries':nrows*ncols-nnz,'unresolved_identity_rows':0,
        'raw_sha256':digest_file(r/C['source_file']),'integer_count_check':True})
    paths.append(audit)
    save_json(receipt,{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in paths},'source':str(r/C['source_file'])})
    LOGGER.info('named_counts_complete shape=%s nonzero=%d',dim.tolist(),nnz)


if __name__=='__main__':main()
