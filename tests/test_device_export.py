"""DDRC-24/Dirac file interchange. All sources are synthetic and local."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.signal import sosfreqz

from script.raspi_drc import device_export as export, hat_profile, server
from script.raspi_drc.camilla import protected_preview
from script.raspi_drc.filters import signal_sos
from script.raspi_drc.input_design import sos_for_peq
from script.raspi_drc.model import fingerprint, load
from script.raspi_drc.paths import CONFIG_DIR


class DeviceExportTest(unittest.TestCase):
    def setUp(self):
        self.run = 'a' * 32
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / 'hat_measurement' / self.run
        self.folder.mkdir(parents=True)
        self.patch = patch.object(hat_profile, 'RUNS_DIR', Path(folder.name))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.cfg = load(CONFIG_DIR / 'mock_settings.json')
        self.cfg['hat_workflow'] = load()['hat_workflow']
        self.cfg['outputs'][3].update(trim_db=-3, polarity=-1)
        self.peq = {'out1': [dict(type='PK', frequency_hz=1245, gain_db=-2, q=2)]}
        self.prepare()

    def prepare(self, **kwargs):
        device = self.cfg['hat_workflow']['playback_device']
        native, self.m = protected_preview(self.cfg, device, device, filters=self.peq, **kwargs)
        self.report = dict(complete=True, target_points=[[20, 4.25], [1000, 0], [20000, -5]],
                           selected_filters=self.peq, selected_input_eq=self.m.get('input_eq', {}),
                           settings_hash=self.m['settings_hash'], selected_delays=kwargs.get('delays', {}))
        self.write('candidate', native)
        self.write('manifest', self.m)
        self.write('report', self.report)

    def write(self, name, value):
        (self.folder / (name+'.json')).write_text(json.dumps(value))

    def download(self, kind, **extra):
        return export.download(dict(id=[self.run], format=[kind], **extra))

    def test_native_xml_filter_bank_and_round_trip(self):
        name, mime, body = self.download('xml')
        self.assertIn(self.m['created_date'], name)
        self.assertTrue(name.endswith('.xml'))
        root = ET.fromstring(body)
        self.assertEqual(root.findtext('dspversion'), '101')
        self.assertEqual([x.tag for x in root][9:-1], ['item']*88+['filter']*48)
        self.assertEqual((len(root.findall('item')), len(root.findall('filter'))), (88, 48))
        values = {x.get('name'): x for x in root if 'name' in x.attrib}
        self.assertEqual(values['Mixer_0_0_status'].findtext('dec'), '2')
        self.assertEqual(values['Mixer_0_1_status'].findtext('dec'), '1')
        self.assertEqual(values['polarity_out_4_0'].findtext('dec'), '1')
        self.assertAlmostEqual(float(values['DGain_4_0'].findtext('dec')), self.m['outputs'][3]['headroom_gain_db']-3)
        self.assertEqual(values['PEQ_1_1'].findtext('bypass'), '0')
        self.assertEqual(values['PEQ_1_2'].findtext('bypass'), '1')
        self.assertFalse(root.findtext('link'))
        addresses = []
        for item in root.findall('item')+root.findall('filter'):
            i = int(item.get('addr'))
            addresses.extend(range(i, i+len(item.findtext('hex').split(','))))
        self.assertEqual(sorted(addresses), list(range(448)))
        bank = []
        for key in ('BPF_1_1', 'BPF_1_5', 'PEQ_1_1'):
            entry = values[key]
            coeff = list(map(float, entry.findtext('dec').split(',')))
            self.assertEqual([struct.pack('>f', v).hex() for v in coeff], entry.findtext('hex').split(','))
            for b0,b1,b2,a1,a2 in np.asarray(coeff).reshape(-1,5):
                bank.append([b0,b1,b2,1,-a1,-a2])
        ref = np.vstack((signal_sos(self.cfg['outputs'][0],48000),sos_for_peq(self.peq['out1'],48000)))
        np.testing.assert_allclose(sosfreqz(bank,4096)[1],sosfreqz(ref,4096)[1],atol=1e-10)

    def test_target_uses_saved_points_and_optional_curtains(self):
        name, _, data = self.download('dirac', low=['50.036'], high=['1000.88'])
        self.assertTrue(name.endswith('.targetcurve'))
        self.assertIn(b'\nDEVICENAME\nDDRC-24\nBREAKPOINTS\n0 4.25\n20 4.25\n', data)
        self.assertTrue(data.endswith(b'24000 -5\nLOWLIMITHZ\n50.036\nHIGHLIMITHZ\n1000.88\n'))
        self.assertIn(b'LOWLIMITHZ\n71\nHIGHLIMITHZ\n16000', self.download('dirac')[2])
        for low in ('nan', 'inf', '-1', '24000'):
            with self.assertRaises(ValueError):
                self.download('dirac', low=[low])
        self.write('report', dict(self.report, target_points=[[100,0],[100,1]]))
        with self.assertRaises(ValueError):
            self.download('dirac')

    def test_input_peq_folds_into_only_the_corresponding_outputs(self):
        self.prepare(input_eq={'left':dict(peq=[dict(type='PK',frequency_hz=900,gain_db=-1,q=1)])})
        root = ET.fromstring(self.download('xml')[2])
        active = [x.get('name') for x in root.findall('filter')
                  if x.get('name').startswith('PEQ') and x.findtext('bypass')=='0']
        self.assertEqual(active, ['PEQ_1_1','PEQ_1_2','PEQ_3_1'])

    def test_cascaded_xo_and_nonzero_delay_are_explicit(self):
        self.cfg['outputs'][0]['crossover']=[dict(type='highpass',frequency_hz=120,order=4,family='linkwitz_riley')]
        self.prepare(delays={'out1':48})
        with self.assertRaises(ValueError):
            self.download('xml')
        with ZipFile(BytesIO(self.download('zip')[2])) as archive:
            self.assertFalse(any(f.endswith('.xml') for f in archive.namelist()))
            self.assertIn('1.000',archive.read('settings.csv').decode())
            for key, n in [('xover',8), ('peq',10)]:
                data = archive.read('OUT1-'+key+'.txt').decode()
                self.assertEqual(data.count('biquad'), n)
                self.assertTrue(data.startswith('biquad1,'))
                self.assertFalse(data.rstrip().endswith(','))
            self.assertIn('遅延', archive.read('README.txt').decode())

    def test_reject_modified_missing_and_unsupported(self):
        for prop, val in [('sample_rate',96000),('configuration_hash','invalid'),('source','measurement')]:
            self.write('manifest',dict(self.m,**{prop:val}))
            with self.assertRaises(ValueError):
                self.download('xml')
        for field, value in [('physical_channel',5),('order',12),('polarity',0),('fir_taps',1024)]:
            bad=deepcopy(self.m)
            bad['outputs'][0][field]=value
            self.write('manifest',bad)
            with self.assertRaises(ValueError):
                self.download('xml')
        with self.assertRaises(ValueError):
            export.download(dict(id=['../bad'],format=['xml']))
        with self.assertRaises(ValueError):
            export.download(dict(id=[self.run],format=['xml','dirac']))
        self.assertTrue(self.download('dirac')[2])

    def test_reject_silent_transfer_change(self):
        self.m['outputs'][0]['protection_hz'][0] += 1
        self.write('manifest', self.m)
        with self.assertRaisesRegex(ValueError, '元のDSP構成'):
            self.download('xml')

    def test_non_dirac_fir_is_explicitly_excluded(self):
        self.m['outputs'][1]['fir_taps'] = 1024
        self.write('manifest', self.m)
        with self.assertRaisesRegex(ValueError, 'FIR'):
            self.download('xml')
        with ZipFile(BytesIO(self.download('zip')[2])) as archive:
            self.assertIn('FIRは移行対象外', archive.read('README.txt').decode())
            self.assertFalse(any(f.endswith('.xml') for f in archive.namelist()))

    def test_api_is_read_only_and_rejects_invalid_queries(self):
        handler=object.__new__(server.Handler)
        handler.allowed_origin=lambda: 'test'
        responses=[]
        handler.send_bytes=lambda data,kind,status=200,**kwargs: responses.append((status,kind,data))
        before={p.name:fingerprint(p.read_text()) for p in self.folder.iterdir()}
        for suffix,status in [('format=xml',200),('format=dirac',200),('format=zip',200),
                              ('format=xml&format=zip',400),('format=bad',400)]:
            handler.path='/api/hat/exchange?id='+self.run+'&'+suffix
            handler.do_GET()
            self.assertEqual(responses[-1][0],status)
        self.assertEqual(before,{p.name:fingerprint(p.read_text()) for p in self.folder.iterdir()})
