"""Read the prepared UTSA target intervals from sorted Ethernet captures."""
from contextlib import contextmanager
from pathlib import Path
import socket
from scapy.utils import RawPcapReader
from extract_features_syn_sketches import decode

@contextmanager
def segment(args,root,g,size):
    source=g.source.iloc[0]
    if Path(source).name!=source or not g.label_method.eq('inferred_source').all():
        raise ValueError('Expected UTSA source labels')
    p=args.replay/(source+'.classic')
    begin=g.source_start.iloc[0]
    warm=5
    duration=warm+len(g)*size
    keys={socket.inet_aton('10.0.1.2')}
    def stream():
        origin=None
        previous=-1
        with RawPcapReader(str(p)) as packets:
            for buf,meta in packets:
                if getattr(meta,'linktype',getattr(packets,'linktype',None))!=1:
                    raise ValueError('Expected Ethernet capture')
                if hasattr(meta,'tshigh'):
                    ns=((meta.tshigh<<32)+meta.tslow)*10**9//meta.tsresol
                else:
                    ns=meta.sec*10**9+meta.usec*(1 if packets.nano else 1000)
                if origin is None:
                    origin=int(begin-warm)*10**9
                t=(ns-origin)/1e9
                if t<0:continue
                if t>=duration:break
                if t<previous:raise ValueError('Capture out of order')
                previous=t
                obs=decode(buf,keys)
                if obs:yield (t,*obs)
    yield stream,warm,duration
