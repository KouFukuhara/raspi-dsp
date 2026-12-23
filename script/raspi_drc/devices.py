"""Read-only ALSA inventory from kernel metadata, without opening PCM devices."""
import re
from pathlib import Path


def read(path):
    try:
        return path.read_text(errors='replace').strip()
    except OSError:
        return ''


def fields(content):
    return dict((key.strip(), value.strip()) for key, value in
                (line.split(':', 1) for line in content.splitlines() if ':' in line))


def usb_formats(content, direction):
    section = content.partition(direction.capitalize() + ':')[2]
    section = re.split(r'\n(?:Playback|Capture):', section, maxsplit=1)[0]
    result = []
    for alt in re.split(r'\n\s+Altset \d+\s*\n', section):
        values = fields(alt)
        if all(key in values for key in ('Format', 'Channels', 'Rates')):
            result.append({'format': values['Format'], 'channels': values['Channels'],
                           'rates': values['Rates']})
    return result


def inventory(root=Path('/proc/asound'), dev_root=Path('/dev/snd')):
    cards = {}
    card_text = read(root/'cards')
    for match in re.finditer(r'^\s*(\d+)\s+\[([^]]+)\]:\s*(.+?)\s+-\s+(.+)$', card_text, re.M):
        number, card_id, driver, name = match.groups()
        cards[int(number)] = (card_id.strip(), driver, name)
    devices = []
    for line in read(root/'pcm').splitlines():
        match = re.match(r'(\d+)-(\d+):\s*(.*?)\s*:\s*(.*)', line)
        if not match:
            continue
        card, pcm = map(int, match.groups()[:2])
        if card not in cards:
            continue
        card_id, driver, name = cards[card]
        directory = root/f'card{card}'
        for direction, suffix in (('playback', 'p'), ('capture', 'c')):
            if not re.search(rf'\b{direction}\s+\d+', match[4]):
                continue
            pcm_dir = directory/f'pcm{pcm}{suffix}'
            substreams = []
            for sub in sorted(pcm_dir.glob('sub*')):
                status = read(sub/'status')
                params = fields(read(sub/'hw_params'))
                substreams.append({'state': fields(status).get('state', status if status == 'closed' else 'unknown'),
                                   'channels': params.get('channels'), 'rate': params.get('rate'),
                                   'format': params.get('format')})
            devices.append({'name': name, 'driver': driver, 'pcm_name': match[3],
                            'address': f'hw:CARD={card_id},DEV={pcm}', 'direction': direction,
                            'formats': usb_formats(read(directory/f'stream{pcm}'), direction),
                            'substreams': substreams,
                            'device_node_visible': (dev_root/f'pcmC{card}D{pcm}{suffix}').exists()})
    return {'available': bool(card_text), 'devices': devices}
