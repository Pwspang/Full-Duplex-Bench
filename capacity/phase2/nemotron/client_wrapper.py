#!/usr/bin/env python3
"""Reuse the unchanged client, with only a B2(c) late-join schedule adapter."""
import asyncio, copy, sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'fdb/capacity/loadgen'))
import run_load as c
if '--late-join' in sys.argv:
    sys.argv.remove('--late-join')
    original=c.session
    async def late_session(a,index,url,offset,phase,*args):
        a=copy.copy(a);a.start='late_join';a.duration=420 if index<3 else 120
        if index==3:
            epoch,frame_epoch,ready=args[-3:]
            # Join the launch barrier without opening an idle WebSocket for five minutes.
            ready[index]=1
            while epoch.value==0:await asyncio.sleep(.002)
            await c.until(epoch.value+300_000_000_000)
        return await original(a,index,url,0 if index<3 else 300,phase,*args)
    c.session=late_session
c.main()
