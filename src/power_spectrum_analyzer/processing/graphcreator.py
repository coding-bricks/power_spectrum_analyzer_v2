#from gui.src.discosscan import CLIGHT
from os import close, remove

import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT
from matplotlib.ticker import MaxNLocator
from matplotlib.figure import Figure
import matplotlib.colors as mcolors
from matplotlib import colors
import numpy as np

from PyQt5.QtWidgets import QDialog, QVBoxLayout, QWidget, QTabWidget



#class GraphCreator(QtCore.QThread):
class GraphCreator:

    def __init__(self):

        # *** VERY IMPORTANT ***
        # A fig and ax should never created as static variables e.i. declared between the class name and the __init__ function
        # This because once the user quits from the application, the latter triggers a "segmentation fault" error which is associated to QFont of QTimer issues
        # This happens because the fig generated and attached to the canvas is never properly destroyed before closing the application
        # fig and ax must be created in the __init__ method or inside a function
        # to properly clear the memory before closing the application, fig and ax should be deleted by using the following comands:
        # <your_ax>.remove()
        # plt.close(<your_fig>)

        pass

   

    def create_MPL_empty_plot(self, title):

        # Regardless of the figure size, the figure then fills all the vertical layout if the latter has a big dimensions
        fig = plt.figure(figsize=(5, 3), dpi=100, facecolor=(241/255, 248/255, 255/255), layout='constrained')
        fig.suptitle('')
        ax = fig.add_subplot()
        # Set the limits for the x and y axes
        ax.set_xlim(0, 1024)
        ax.set_ylim(0, 10)
        # Optionally, set the title and labels
        ax.set_title(title)
        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel("Amplitude")
        # Set the background color of the plot area (axes) using RGB values
        ax.set_facecolor((241/255, 248/255, 255/255))  # Light blue background for the plot area (RGB: 0.9, 0.9, 1)
        # Add a grid to the plot
        ax.grid(True)

        plt.tight_layout()

        # Create a canvas widget for the plot
        canvas = FigureCanvas(fig)

        return canvas

     

    def create_power_spectrum_plot(self, psd_pol0, psd_pol1, nchan, f0, bw, title):

        samplingFrequency = nchan
        samplingInterval = 1 / nchan
        freq = np.fft.fftfreq(samplingFrequency, samplingInterval)
        freq_abs_val = np.fft.fftshift((freq/1024*bw)+f0)

        # USIAMO Figure() DIRETTAMENTE INVECE DI plt.figure() PER EVITARE IL WARNING SULLE 20 FIGURE
        fig = Figure(figsize=(5, 3), dpi=100, facecolor=(241/255, 248/255, 255/255), layout='constrained')
        ax = fig.add_subplot(111)

        ax.grid(True)
        ax.set_title(title)
        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel("Amplitude [AU]")
        ax.set_facecolor((241/255, 248/255, 255/255))

        line = [None] * 2
        lines = []

        (line[0], ) = ax.step(freq_abs_val, np.fft.fftshift(np.array(psd_pol0).real), where='mid', label='POL [LEFT]', linewidth=1)
        lines.append(line[0]) 
        (line[1], ) = ax.step(freq_abs_val, np.fft.fftshift(np.array(psd_pol1).real), where='mid', label='POL [RIGHT]', linewidth=1)
        lines.append(line[1]) 

        leg = ax.legend(fancybox=True, shadow=True)

        map_legend_to_ax = {}
        pickradius = 5

        for legend_line, ax_line in zip(leg.get_lines(), lines):
            legend_line.set_picker(pickradius)
            map_legend_to_ax[legend_line] = ax_line
        
        def on_pick(event):
            legend_line = event.artist
            if legend_line not in map_legend_to_ax:
                return
            ax_line = map_legend_to_ax[legend_line]
            visible = not ax_line.get_visible()
            ax_line.set_visible(visible)
            legend_line.set_alpha(1.0 if visible else 0.2)
            fig.canvas.draw()

        canvas = FigureCanvas(fig)
        canvas.mpl_connect('pick_event', on_pick)
        leg.set_draggable(True)

        toolbar = NavigationToolbar2QT(canvas, None)

        return canvas, toolbar




class AdvancedDiagnosticsDialog(QDialog):
    def __init__(
        self,
        parent=None,
        fft_raw=None,
        fft_clean=None,
        freqs=None,
        fft_raw_rr=None,
        fft_clean_rr=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Advanced RFI & Pulsar QA Diagnostics")
        self.resize(1100, 780)

        main_layout = QVBoxLayout(self)

        # Tab widget for dual-polarization inspection
        self.tabs = QTabWidget(self)
        main_layout.addWidget(self.tabs)

        # Build independent canvas + toolbar for POL [LEFT] (LL) and POL [RIGHT] (RR)
        self.tab_ll, self.fig_ll, self.axes_ll, self.canvas_ll, self.toolbar_ll = self._create_pol_tab()
        self.tab_rr, self.fig_rr, self.axes_rr, self.canvas_rr, self.toolbar_rr = self._create_pol_tab()

        self.tabs.addTab(self.tab_ll, "POL [LEFT] (LL)")
        self.tabs.addTab(self.tab_rr, "POL [RIGHT] (RR)")

        # Data buffers
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = fft_clean
        self.fft_raw_rr = fft_raw_rr
        self.fft_clean_rr = fft_clean_rr
        self.freqs = freqs

        self.plot_all()

    def _create_pol_tab(self):
        """Creates a self-contained tab widget with its own NavigationToolbar and 2x2 Figure."""
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)

        fig = Figure(figsize=(11, 7), dpi=100)
        axes = fig.subplots(2, 2)
        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar2QT(canvas, tab)

        # Map legend artists -> plotted lines for interactive toggling
        canvas._legend_map = {}

        def on_pick(event):
            legend_line = event.artist
            if legend_line not in canvas._legend_map:
                return
            ax_line = canvas._legend_map[legend_line]
            visible = not ax_line.get_visible()
            ax_line.set_visible(visible)
            legend_line.set_alpha(1.0 if visible else 0.2)
            canvas.draw_idle()

        canvas.mpl_connect('pick_event', on_pick)

        tab_layout.addWidget(toolbar)
        tab_layout.addWidget(canvas)

        return tab, fig, axes, canvas, toolbar

    def _make_legend_interactive(self, canvas, ax, lines, pickradius=5):
        """Creates a draggable legend with clickable entries to toggle line visibility."""
        leg = ax.legend(loc='upper right', fontsize=8, fancybox=True, shadow=True)
        leg.set_draggable(True)
        for legend_line, ax_line in zip(leg.get_lines(), lines):
            legend_line.set_picker(pickradius)
            canvas._legend_map[legend_line] = ax_line
        return leg

    def update_data_explicit(
        self,
        fft_raw,
        psd_clean_time_domain,
        freqs=None,
        fft_raw_rr=None,
        psd_clean_time_domain_rr=None,
    ):
        """Receives cleaned 2D time-domain PSD matrices directly and triggers re-plotting."""
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = psd_clean_time_domain
        if fft_raw_rr is not None:
            self.fft_raw_rr = fft_raw_rr
        if psd_clean_time_domain_rr is not None:
            self.fft_clean_rr = psd_clean_time_domain_rr
        if freqs is not None:
            self.freqs = freqs

        self.plot_all()

    def update_data(
        self,
        fft_raw,
        fft_clean,
        freqs=None,
        fft_raw_rr=None,
        fft_clean_rr=None,
    ):
        """Real-time data update for both polarizations."""
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = fft_clean
        self.fft_raw_rr = fft_raw_rr
        self.fft_clean_rr = fft_clean_rr
        if freqs is not None:
            self.freqs = freqs

        self.plot_all()

    def _extract_power_data(self, fft_matrix):
        """Extracts the frequency-shifted 2D PSD matrix, 1D Time Series, and 1D Bandpass."""
        if fft_matrix is None:
            return None, None, None

        if not np.iscomplexobj(fft_matrix) and fft_matrix.ndim == 2:
            psd_2d = fft_matrix.copy()
        else:
            psd_2d = fft_matrix.real**2 + fft_matrix.imag**2

        # Apply fftshift along the frequency axis (axis=1)
        psd_2d_shifted = np.fft.fftshift(psd_2d, axes=1)
        bandpass_1d = np.mean(psd_2d_shifted, axis=0)
        time_series_1d = np.mean(psd_2d, axis=1)

        return psd_2d_shifted, bandpass_1d, time_series_1d

    def _plot_single_pol(self, fig, axes, canvas, fft_raw, fft_clean, pol_label):
        """Renders the 2x2 diagnostic grid for a single polarization channel."""
        canvas._legend_map.clear()
        for row in axes:
            for ax in row:
                ax.clear()

        psd_raw_2d, bp_raw, ts_raw = self._extract_power_data(fft_raw)
        psd_clean_2d, bp_clean, ts_clean = self._extract_power_data(fft_clean)

        if psd_raw_2d is None:
            axes[0, 0].set_title(f"1D Bandpass - {pol_label} (Waiting for data...)")
            axes[0, 1].set_title(f"1D Time Series - {pol_label} (Waiting for data...)")
            axes[1, 0].set_title(f"2D RAW Waterfall - {pol_label} (Waiting for data...)")
            axes[1, 1].set_title(f"2D FILTERED Waterfall - {pol_label} (Waiting for data...)")
            fig.tight_layout()
            canvas.draw()
            return

        n_time_raw, n_chan = psd_raw_2d.shape
        x_freq = self.freqs if self.freqs is not None else np.arange(n_chan)

        # --- 1. 1D BANDPASS (RAW vs FILTERED) ---
        bp_lines = []
        (line_bp_raw,) = axes[0, 0].plot(x_freq, bp_raw, color='orange', alpha=0.7, label='RAW', linewidth=1)
        bp_lines.append(line_bp_raw)
        if bp_clean is not None:
            (line_bp_clean,) = axes[0, 0].plot(x_freq, bp_clean, color='#1f77b4', label='FILTERED', linewidth=1.2)
            bp_lines.append(line_bp_clean)

        axes[0, 0].set_title(f"Time-Averaged Bandpass ({pol_label})")
        axes[0, 0].set_xlabel("Frequency [MHz]" if self.freqs is not None else "Channel")
        axes[0, 0].set_ylabel("Mean Power")
        self._make_legend_interactive(canvas, axes[0, 0], bp_lines)
        axes[0, 0].grid(True, alpha=0.3)

        # --- 2. 1D INTEGRATED TIME SERIES (RAW vs FILTERED) ---
        ts_lines = []
        time_axis_raw = np.arange(n_time_raw)
        (line_ts_raw,) = axes[0, 1].plot(time_axis_raw, ts_raw, color='red', alpha=0.6, label='RAW', linewidth=0.8)
        ts_lines.append(line_ts_raw)

        if ts_clean is not None:
            n_time_clean = len(ts_clean)
            time_axis_clean = np.arange(n_time_clean)
            (line_ts_clean,) = axes[0, 1].plot(time_axis_clean, ts_clean, color='navy', alpha=0.8, label='FILTERED', linewidth=0.8)
            ts_lines.append(line_ts_clean)

        axes[0, 1].set_title(f"Integrated Time Series ({pol_label})")
        axes[0, 1].set_xlabel(f"Time Iterations (Subset: {n_time_raw})")
        axes[0, 1].set_ylabel("Total Power")
        axes[0, 1].tick_params(axis='x', labelsize=8)
        self._make_legend_interactive(canvas, axes[0, 1], ts_lines)
        axes[0, 1].grid(True, alpha=0.3)

        # --- TEMPORAL DOWNSAMPLING FOR DISPLAY ---
        max_display_rows = 600

        if n_time_raw > max_display_rows:
            block_raw = n_time_raw // max_display_rows
            raw_waterfall_ds = psd_raw_2d[:block_raw * max_display_rows].reshape(
                max_display_rows, block_raw, n_chan
            ).mean(axis=1)
        else:
            raw_waterfall_ds = psd_raw_2d

        # --- 3. 2D RAW WATERFALL ---
        vmin_raw = np.percentile(raw_waterfall_ds, 2)
        vmax_raw = np.percentile(raw_waterfall_ds, 98)

        axes[1, 0].imshow(
            raw_waterfall_ds.T, aspect='auto', origin='lower', cmap='viridis',
            vmin=vmin_raw, vmax=vmax_raw, extent=[0, n_time_raw, x_freq[0], x_freq[-1]]
        )
        axes[1, 0].set_title(f"Waterfall Spectrogram - RAW ({pol_label})")
        axes[1, 0].set_xlabel(f"Time Iterations (0 - {n_time_raw})")
        axes[1, 0].set_ylabel("Frequency [MHz]" if self.freqs is not None else "Channel")

        # --- 4. 2D FILTERED WATERFALL ---
        if psd_clean_2d is not None:
            n_time_clean = psd_clean_2d.shape[0]

            if n_time_clean > max_display_rows:
                block_clean = n_time_clean // max_display_rows
                clean_waterfall_ds = psd_clean_2d[:block_clean * max_display_rows].reshape(
                    max_display_rows, block_clean, n_chan
                ).mean(axis=1)
            else:
                clean_waterfall_ds = psd_clean_2d

            vmin_clean = np.percentile(clean_waterfall_ds, 2)
            vmax_clean = np.percentile(clean_waterfall_ds, 98)

            axes[1, 1].imshow(
                clean_waterfall_ds.T, aspect='auto', origin='lower', cmap='viridis',
                vmin=vmin_clean, vmax=vmax_clean, extent=[0, n_time_clean, x_freq[0], x_freq[-1]]
            )
            axes[1, 1].set_title(f"Waterfall Spectrogram - FILTERED ({pol_label})")
            axes[1, 1].set_xlabel(f"Time Iterations (0 - {n_time_clean})")
        else:
            axes[1, 1].text(
                0.5, 0.5, "Press FILTER to compute cleaned data",
                ha='center', va='center', transform=axes[1, 1].transAxes
            )
            axes[1, 1].set_title(f"Waterfall Spectrogram - FILTERED ({pol_label})")
            axes[1, 1].set_xlabel("Time Iterations")

        axes[1, 1].set_ylabel("Frequency [MHz]" if self.freqs is not None else "Channel")

        fig.tight_layout()
        canvas.draw()

    def plot_all(self):
        """Updates both polarization tabs."""
        self._plot_single_pol(
            self.fig_ll, self.axes_ll, self.canvas_ll,
            self.fft_raw_ll, self.fft_clean_ll, "POL [LEFT]"
        )
        self._plot_single_pol(
            self.fig_rr, self.axes_rr, self.canvas_rr,
            self.fft_raw_rr, self.fft_clean_rr, "POL [RIGHT]"
        )

    def closeEvent(self, event):
        """Explicitly clears Matplotlib figures upon closing the dialog."""
        self.fig_ll.clf()
        self.fig_rr.clf()
        super().closeEvent(event)

 



class DiagnosticsPanelWidget(QWidget):
    BG_COLOR = (241 / 255, 248 / 255, 255 / 255)

    def __init__(
        self,
        parent=None,
        fft_raw=None,
        fft_clean=None,
        freqs=None,
        fft_raw_rr=None,
        fft_clean_rr=None,
    ):
        super().__init__(parent)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Tab widget for dual-polarization inspection
        self.tabs = QTabWidget(self)
        main_layout.addWidget(self.tabs)

        # Build independent canvas + toolbar for POL [LEFT] (LL) and POL [RIGHT] (RR)
        self.tab_ll, self.fig_ll, self.axes_ll, self.canvas_ll, self.toolbar_ll = self._create_pol_tab()
        self.tab_rr, self.fig_rr, self.axes_rr, self.canvas_rr, self.toolbar_rr = self._create_pol_tab()

        self.tabs.addTab(self.tab_ll, "POL [LEFT] (LL)")
        self.tabs.addTab(self.tab_rr, "POL [RIGHT] (RR)")

        # Data buffers
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = fft_clean
        self.fft_raw_rr = fft_raw_rr
        self.fft_clean_rr = fft_clean_rr
        self.freqs = freqs

        # Render initial empty 2x2 grids on both tabs
        self.plot_all()

    def _create_pol_tab(self):
        """Creates a self-contained tab widget with its own NavigationToolbar and 2x2 Figure."""
        tab = QWidget()
        tab.setStyleSheet("background-color: rgb(241, 248, 255);")
        tab_layout = QVBoxLayout(tab)

        fig = Figure(figsize=(11, 7), dpi=100, facecolor=self.BG_COLOR)
        axes = fig.subplots(2, 2)
        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar2QT(canvas, tab)

        # Map legend artists -> plotted lines for interactive toggling
        canvas._legend_map = {}

        def on_pick(event):
            legend_line = event.artist
            if legend_line not in canvas._legend_map:
                return
            ax_line = canvas._legend_map[legend_line]
            visible = not ax_line.get_visible()
            ax_line.set_visible(visible)
            legend_line.set_alpha(1.0 if visible else 0.2)
            canvas.draw_idle()

        canvas.mpl_connect('pick_event', on_pick)

        tab_layout.addWidget(toolbar)
        tab_layout.addWidget(canvas)

        return tab, fig, axes, canvas, toolbar

    def _make_legend_interactive(self, canvas, ax, lines, pickradius=5):
        """Creates a draggable legend with clickable entries to toggle line visibility."""
        leg = ax.legend(loc='upper right', fontsize=8, fancybox=True, shadow=True)
        leg.set_draggable(True)
        for legend_line, ax_line in zip(leg.get_lines(), lines):
            legend_line.set_picker(pickradius)
            canvas._legend_map[legend_line] = ax_line
        return leg

    def update_data_explicit(
        self,
        fft_raw,
        psd_clean_time_domain,
        freqs=None,
        fft_raw_rr=None,
        psd_clean_time_domain_rr=None,
    ):
        """Receives cleaned 2D time-domain PSD matrices directly and triggers re-plotting."""
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = psd_clean_time_domain
        if fft_raw_rr is not None:
            self.fft_raw_rr = fft_raw_rr
        if psd_clean_time_domain_rr is not None:
            self.fft_clean_rr = psd_clean_time_domain_rr
        if freqs is not None:
            self.freqs = freqs

        self.plot_all()

    def update_data(
        self,
        fft_raw,
        fft_clean,
        freqs=None,
        fft_raw_rr=None,
        fft_clean_rr=None,
    ):
        """Real-time data update for both polarizations."""
        self.fft_raw_ll = fft_raw
        self.fft_clean_ll = fft_clean
        self.fft_raw_rr = fft_raw_rr
        self.fft_clean_rr = fft_clean_rr
        if freqs is not None:
            self.freqs = freqs

        self.plot_all()

    def _extract_power_data(self, fft_matrix):
        """Extracts the frequency-shifted 2D PSD matrix, 1D Time Series, and 1D Bandpass."""
        if fft_matrix is None:
            return None, None, None

        if not np.iscomplexobj(fft_matrix) and fft_matrix.ndim == 2:
            psd_2d = fft_matrix.copy()
        else:
            psd_2d = fft_matrix.real**2 + fft_matrix.imag**2

        # Apply fftshift along the frequency axis (axis=1)
        psd_2d_shifted = np.fft.fftshift(psd_2d, axes=1)
        bandpass_1d = np.mean(psd_2d_shifted, axis=0)
        time_series_1d = np.mean(psd_2d, axis=1)

        return psd_2d_shifted, bandpass_1d, time_series_1d

    def _plot_single_pol(self, fig, axes, canvas, fft_raw, fft_clean, pol_label):
        """Renders the 2x2 diagnostic grid for a single polarization channel."""
        canvas._legend_map.clear()
        fig.set_facecolor(self.BG_COLOR)

        for row in axes:
            for ax in row:
                ax.clear()
                ax.set_facecolor(self.BG_COLOR)

        psd_raw_2d, bp_raw, ts_raw = self._extract_power_data(fft_raw)
        psd_clean_2d, bp_clean, ts_clean = self._extract_power_data(fft_clean)

        if psd_raw_2d is None:
            axes[0, 0].set_title(f"Time-Averaged Bandpass ({pol_label})")
            axes[0, 0].set_xlabel("Frequency [MHz]")
            axes[0, 0].set_ylabel("Mean Power")
            axes[0, 0].grid(True, alpha=0.3)

            axes[0, 1].set_title(f"Integrated Time Series ({pol_label})")
            axes[0, 1].set_xlabel("Time Iterations")
            axes[0, 1].set_ylabel("Total Power")
            axes[0, 1].grid(True, alpha=0.3)

            axes[1, 0].set_title(f"Waterfall Spectrogram - RAW ({pol_label})")
            axes[1, 0].set_xlabel("Time Iterations")
            axes[1, 0].set_ylabel("Frequency [MHz]")
            axes[1, 0].grid(True, alpha=0.3)

            axes[1, 1].set_title(f"Waterfall Spectrogram - FILTERED ({pol_label})")
            axes[1, 1].set_xlabel("Time Iterations")
            axes[1, 1].set_ylabel("Frequency [MHz]")
            axes[1, 1].grid(True, alpha=0.3)

            fig.tight_layout()
            canvas.draw()
            return

        n_time_raw, n_chan = psd_raw_2d.shape
        x_freq = self.freqs if self.freqs is not None else np.arange(n_chan)

        # --- 1. 1D BANDPASS (RAW vs FILTERED) ---
        bp_lines = []
        (line_bp_raw,) = axes[0, 0].plot(x_freq, bp_raw, color='orange', alpha=0.7, label='RAW', linewidth=1)
        bp_lines.append(line_bp_raw)
        if bp_clean is not None:
            (line_bp_clean,) = axes[0, 0].plot(x_freq, bp_clean, color='#1f77b4', label='FILTERED', linewidth=1.2)
            bp_lines.append(line_bp_clean)

        axes[0, 0].set_title(f"Time-Averaged Bandpass ({pol_label})")
        axes[0, 0].set_xlabel("Frequency [MHz]" if self.freqs is not None else "Channel")
        axes[0, 0].set_ylabel("Mean Power")
        self._make_legend_interactive(canvas, axes[0, 0], bp_lines)
        axes[0, 0].grid(True, alpha=0.3)

        # --- 2. 1D INTEGRATED TIME SERIES (RAW vs FILTERED) ---
        ts_lines = []
        time_axis_raw = np.arange(n_time_raw)
        (line_ts_raw,) = axes[0, 1].plot(time_axis_raw, ts_raw, color='red', alpha=0.6, label='RAW', linewidth=0.8)
        ts_lines.append(line_ts_raw)

        if ts_clean is not None:
            n_time_clean = len(ts_clean)
            time_axis_clean = np.arange(n_time_clean)
            (line_ts_clean,) = axes[0, 1].plot(time_axis_clean, ts_clean, color='navy', alpha=0.8, label='FILTERED', linewidth=0.8)
            ts_lines.append(line_ts_clean)

        axes[0, 1].set_title(f"Integrated Time Series ({pol_label})")
        axes[0, 1].set_xlabel(f"Time Iterations (Subset: {n_time_raw})")
        axes[0, 1].set_ylabel("Total Power")
        axes[0, 1].tick_params(axis='x', labelsize=8)
        self._make_legend_interactive(canvas, axes[0, 1], ts_lines)
        axes[0, 1].grid(True, alpha=0.3)

        # --- TEMPORAL DOWNSAMPLING FOR DISPLAY ---
        max_display_rows = 600

        if n_time_raw > max_display_rows:
            block_raw = n_time_raw // max_display_rows
            raw_waterfall_ds = psd_raw_2d[:block_raw * max_display_rows].reshape(
                max_display_rows, block_raw, n_chan
            ).mean(axis=1)
        else:
            raw_waterfall_ds = psd_raw_2d

        # --- 3. 2D RAW WATERFALL ---
        vmin_raw = np.percentile(raw_waterfall_ds, 2)
        vmax_raw = np.percentile(raw_waterfall_ds, 98)

        axes[1, 0].imshow(
            raw_waterfall_ds.T, aspect='auto', origin='lower', cmap='viridis',
            vmin=vmin_raw, vmax=vmax_raw, extent=[0, n_time_raw, x_freq[0], x_freq[-1]]
        )
        axes[1, 0].set_title(f"Waterfall Spectrogram - RAW ({pol_label})")
        axes[1, 0].set_xlabel(f"Time Iterations (0 - {n_time_raw})")
        axes[1, 0].set_ylabel("Frequency [MHz]" if self.freqs is not None else "Channel")

        # --- 4. 2D FILTERED WATERFALL ---
        if psd_clean_2d is not None:
            n_time_clean = psd_clean_2d.shape[0]

            if n_time_clean > max_display_rows:
                block_clean = n_time_clean // max_display_rows
                clean_waterfall_ds = psd_clean_2d[:block_clean * max_display_rows].reshape(
                    max_display_rows, block_clean, n_chan
                ).mean(axis=1)
            else:
                clean_waterfall_ds = psd_clean_2d

            vmin_clean = np.percentile(clean_waterfall_ds, 2)
            vmax_clean = np.percentile(clean_waterfall_ds, 98)

            axes[1, 1].imshow(
                clean_waterfall_ds.T, aspect='auto', origin='lower', cmap='viridis',
                vmin=vmin_clean, vmax=vmax_clean, extent=[0, n_time_clean, x_freq[0], x_freq[-1]]
            )
            axes[1, 1].set_title(f"Waterfall Spectrogram - FILTERED ({pol_label})")
            axes[1, 1].set_xlabel(f"Time Iterations (0 - {n_time_clean})")
        else:
            axes[1, 1].text(
                0.5, 0.5, "Press FILTER to compute cleaned data",
                ha='center', va='center', transform=axes[1, 1].transAxes
            )
            axes[1, 1].set_title(f"Waterfall Spectrogram - FILTERED ({pol_label})")
            axes[1, 1].set_xlabel("Time Iterations")

        axes[1, 1].set_ylabel("Frequency [MHz]" if self.freqs is not None else "Channel")

        fig.tight_layout()
        canvas.draw()

    def plot_all(self):
        """Updates both polarization tabs."""
        self._plot_single_pol(
            self.fig_ll, self.axes_ll, self.canvas_ll,
            self.fft_raw_ll, self.fft_clean_ll, "POL [LEFT]"
        )
        self._plot_single_pol(
            self.fig_rr, self.axes_rr, self.canvas_rr,
            self.fft_raw_rr, self.fft_clean_rr, "POL [RIGHT]"
        )

    def clear_figures(self):
        """Explicitly clears Matplotlib figures upon closing the application."""
        self.fig_ll.clf()
        self.fig_rr.clf()
