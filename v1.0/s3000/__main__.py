import argparse
import json
import subprocess
import time
from .acquisition import Acquisition, setup_logging


def main():
    parser=argparse.ArgumentParser(description='S3000: Offline-Simulation, Replay und passiver RS422-Empfang')
    # Prefer the physical scanner. Simulation remains available explicitly via --mode demo.
    parser.add_argument('--mode',choices=['demo','serial','replay'],default='serial')
    parser.add_argument('--port',default='')
    parser.add_argument('--baud',type=int,choices=[9600,19200,38400,125000,250000,500000],default=38400)
    parser.add_argument('--replay',default='')
    parser.add_argument('--record',default='')
    parser.add_argument('--log',default='logs/s3000.log')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('--detector',choices=['tracking','legacy'],default='tracking',
                        help='Personenerkennung: tracking (neu) oder legacy (alte Referenzsektoren)')
    args=parser.parse_args()
    if args.diagnose:
        from serial.tools.list_ports import comports
        print(json.dumps([dict(port=p.device,description=p.description,vid=p.vid,pid=p.pid,serial=p.serial_number) for p in comports()],indent=2))
        for cmd in [['lsusb'],['dmesg','--ctime']]:
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
                text=r.stdout if cmd[0]=='lsusb' else '\n'.join(line for line in r.stdout.splitlines() if any(k in line.lower() for k in ['usb','ftdi','tty','serial']))[-12000:]
                print('$ '+' '.join(cmd)+'\n'+text+r.stderr)
            except (OSError,subprocess.TimeoutExpired) as e: print(e)
        return 0
    if args.seconds<=0: parser.error('--seconds muss positiv sein')
    if args.mode=='serial' and not args.port: parser.error('--mode serial benötigt --port')
    if args.mode=='replay' and not args.replay: parser.error('--mode replay benötigt --replay')
    setup_logging(args.log)
    if not args.headless:
        from .gui import launch
        return launch(args)
    worker=Acquisition(args.mode,args.port,args.baud,args.replay,args.record)
    worker.start(); deadline=time.monotonic()+args.seconds
    try:
        while worker.thread.is_alive() and time.monotonic()<deadline: time.sleep(.05)
    except KeyboardInterrupt: pass
    finally: worker.stop()
    snapshot=worker.snapshot(); scan=snapshot.pop('scan')
    snapshot['last_scan_number']=scan.number if scan else None
    print(json.dumps(snapshot,indent=2))
    return 0 if snapshot['stats'].get('scans') and not snapshot['error'] else 1


if __name__=='__main__':
    raise SystemExit(main())
