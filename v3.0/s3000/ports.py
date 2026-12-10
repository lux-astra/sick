"""Find the serial port of the RS422 adapter."""
from pathlib import Path


BY_ID = Path('/dev/serial/by-id')


def list_ports():
    """All serial ports as dicts: stable path (if any), device, description."""
    from serial.tools.list_ports import comports
    stable = {}
    if BY_ID.is_dir():
        for link in BY_ID.iterdir():
            stable[str(link.resolve())] = str(link)
    ports = []
    for port in comports():
        if port.vid is None and not port.device.startswith(('/dev/ttyUSB', '/dev/ttyACM')):
            continue                      # built-in UARTs that are not adapters
        ports.append({
            'path': stable.get(port.device, port.device),
            'device': port.device,
            'description': port.description or '',
            'usb': f'{port.vid:04x}:{port.pid:04x}' if port.vid is not None else '',
            'serial': port.serial_number or '',
        })
    return sorted(ports, key=lambda p: p['path'])


def auto_port():
    """The single USB serial adapter, or an error message."""
    ports = list_ports()
    if len(ports) == 1:
        return ports[0]['path'], ''
    if not ports:
        return None, 'No USB serial adapter found. Plug in the adapter and start again.'
    names = ', '.join(p['path'] for p in ports)
    return None, f'Several adapters found ({names}). Choose one with --port.'


def print_ports():
    ports = list_ports()
    if not ports:
        print('No USB serial adapter found.')
        print('Plug in the adapter and check: lsusb, ls -l /dev/serial/by-id/')
        return
    for p in ports:
        extra = ' · '.join(x for x in (p['description'], p['usb'], p['serial'] and f"SN {p['serial']}") if x)
        print(p['path'])
        print(f"    {p['device']} · {extra}")
