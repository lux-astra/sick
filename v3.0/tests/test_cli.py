import os
import unittest

os.environ['QT_QPA_PLATFORM'] = 'offscreen'      # never open windows on the desktop

from main import build_parser, check_source            # noqa: E402
from s3000.gui import describe_range, format_range, parse_range   # noqa: E402


class RangeTests(unittest.TestCase):
    def test_missing_or_invalid_means_maximum(self):
        for text in (None, '', 'max', 'MAX', 'abc', '-3', '0', 'nan', 'inf', '80', '49'):
            self.assertIsNone(parse_range(text), text)

    def test_valid_values(self):
        self.assertEqual(parse_range('8'), 8.)
        self.assertEqual(parse_range('3,5'), 3.5)
        self.assertEqual(parse_range(' 12.5m '), 12.5)
        self.assertEqual(parse_range('0.1'), .5)         # clamped to the minimum
        self.assertEqual(format_range(None), 'Max')
        self.assertEqual(format_range(6.), '6')
        self.assertEqual(format_range(3.5), '3.5')

    def test_invalid_values_are_explained(self):
        for text in ('', 'max', '8', '49', '0.5'):
            self.assertIsNone(describe_range(text)[1], text)
        for text, expected in (('abc', 'keine Zahl'), ('nan', 'keine gültige Zahl'), ('1e400', 'keine gültige'),
                               ('0', 'größer als 0'), ('-3', 'größer als 0'), ('80', 'max. 49 m'),
                               ('0.2', 'Minimum')):
            self.assertIn(expected, describe_range(text)[1], text)
        self.assertIn('keine Zahl', describe_range('x' * 10000)[1])

    def test_cli_rejects_bad_sources_and_speed(self):
        self.assertIn('not found', check_source(None, '/does/not/exist.bin'))
        self.assertIn('--list-ports', check_source('/dev/does-not-exist', None))
        self.assertIsNone(check_source(None, __file__))
        self.assertIsNone(check_source(None, None))
        self.assertIn('--port', check_source(None, None, '/tmp/x.bin'))
        self.assertIn('Cannot write', check_source(__file__, None, '/proc/no/such/folder/x.bin'))
        self.assertIsNone(check_source(__file__, None, os.path.join(os.path.dirname(__file__), 'x.bin')))
        self.assertEqual(build_parser().parse_args(['--speed', '2,5']).speed, 2.5)
        for bad in ('0', '-1', 'nan', 'inf', 'abc', '1000'):
            with self.assertRaises(SystemExit), open(os.devnull, 'w') as null:
                import contextlib
                with contextlib.redirect_stderr(null):
                    build_parser().parse_args(['--speed', bad])

    def test_parser(self):
        args = build_parser().parse_args(['--controls', '--range', '7', '--port', 'auto'])
        self.assertTrue(args.controls)
        self.assertEqual(args.view_range, '7')
        self.assertEqual(args.port, 'auto')
        args = build_parser().parse_args([])
        self.assertFalse(args.controls)
        self.assertIsNone(args.view_range)


class WindowTests(unittest.TestCase):
    def test_both_modes_start_and_controls_work(self):
        from PyQt6 import QtCore, QtWidgets
        from s3000.acquisition import Acquisition
        from s3000.gui import ScanWindow
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        normal = ScanWindow(Acquisition('demo'), view_range=None)
        self.assertIsNone(normal.toolbar)
        normal.close()
        window = ScanWindow(Acquisition('demo'), controls=True, view_range=6.)
        loop = QtCore.QEventLoop()
        QtCore.QTimer.singleShot(1500, loop.quit)
        loop.exec()
        self.assertEqual(window.range_input.text(), '6')
        window.range_input.setText('quatsch')
        window.range_input.editingFinished.emit()
        self.assertIsNone(window.view_range)
        window.range_slider.setValue(35)
        self.assertEqual(window.view_range, 3.5)
        self.assertEqual(window.range_input.text(), '3.5')
        window.set_paused(True)
        self.assertEqual(window.pause_button.text(), 'Fortsetzen')
        window.close()


    def test_keys_and_settings_range_field(self):
        from PyQt6 import QtCore, QtWidgets
        from PyQt6.QtTest import QTest
        from s3000.acquisition import Acquisition
        from s3000.gui import ScanWindow
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        worker = Acquisition('demo')
        resets = []
        worker.reset = lambda: resets.append(1)
        window = ScanWindow(worker)                  # normal mode: no toolbar
        window.show()
        QTest.qWaitForWindowExposed(window)

        QTest.keyClick(window, QtCore.Qt.Key.Key_R)
        self.assertEqual(resets, [1])
        QTest.keyClick(window, QtCore.Qt.Key.Key_S)
        self.assertTrue(window.settings_dialog.isVisible())
        QTest.keyClick(window.settings_dialog, QtCore.Qt.Key.Key_R)    # also inside the dialog
        self.assertEqual(resets, [1, 1])
        resets.pop()

        # Typing in the settings field must not trigger the single-key shortcuts.
        field = window.settings_range
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, '10')
        QTest.keyClick(field, QtCore.Qt.Key.Key_Return)
        self.assertEqual(window.view_range, 10.)
        field.selectAll()
        QTest.keyClicks(field, 'rs max')
        QTest.keyClick(field, QtCore.Qt.Key.Key_Return)
        self.assertEqual(resets, [1])
        self.assertTrue(window.settings_dialog.isVisible())
        self.assertIsNone(window.view_range)        # 'rs max' is invalid -> maximum
        self.assertTrue(field.property('invalid'))
        self.assertFalse(window.range_message.isHidden())
        self.assertIn('keine Zahl', window.range_message.text())
        field.selectAll()
        QTest.keyClicks(field, '4,5')
        QTest.keyClick(field, QtCore.Qt.Key.Key_Return)
        self.assertEqual(window.view_range, 4.5)
        self.assertEqual(window.range_hint.text(), 'Sichtweite: 4.5 m')
        self.assertTrue(window.range_message.isHidden())
        self.assertFalse(field.property('invalid'))
        window.close()


if __name__ == '__main__':
    unittest.main()
