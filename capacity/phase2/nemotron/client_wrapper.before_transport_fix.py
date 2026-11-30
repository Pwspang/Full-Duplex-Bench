#!/usr/bin/env python3
"""Reuse the unchanged client, with only a B2(c) late-join schedule adapter."""
import copy, sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'fdb/capacity/loadgen'))
import run_load as c
if '--late-join' in sys.argv:
    sys.argv.remove('--late-join')
    original=c.session
    async def late_session(a,index,url,offset,phase,*args):
        a=copy.copy(a);a.start='late_join';a.duration=420 if index<3 else 120
        return await original(a,index,url,0 if index<3 else 300,phase,*args)
    c.session=late_session
c.main()
