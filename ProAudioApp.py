import sys
import tkinter
import customtkinter as ctk
import sounddevice as sd
import numpy as np
import queue
from scipy.signal import resample, iirfilter, sosfilt_zi, sosfilt
import logging
import math
import json
import os
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- Setup logging ---
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# --- App Theme ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class ProAudioApp(ctk.CTk):
    INITIAL_BUFFER_SIZE = 1024
    PRESETS_DIR = "presets"

    def __init__(self):
        super().__init__()
        self.title("Pro Audio Router")
        self.iconbitmap("E:\\Project\\mic bluetooth\\icon.ico") # <-- Set window/taskbar icon
        self.geometry("850x850")
        self.configure(bg="#181C23")
        self.resizable(True, True)

        # --- Define Theme-Aware Colors ---
        self.colors = {
            "dark": {
                "root_bg": "#181C23",
                "main_frame_bg": "#232733",
                "visualizer_bg": "#232733",
                "visualizer_ax_bg": "#2B2B2B",
                "button_normal_bg": "#1A222D",
                "text": "#FFFFFF",
                "text_accent": "#B2E9FB",
                "combobox_fg": "#1A222D",
                "combobox_dropdown_fg": "#232733",
            },
            "light": {
                "root_bg": "#E1E1E1",
                "main_frame_bg": "#F0F0F0",
                "visualizer_bg": "#F0F0F0",
                "visualizer_ax_bg": "#E5E5E5",
                "button_normal_bg": "#D0D0D0",
                "text": "#000000",
                "text_accent": "#007ACC",
                "combobox_fg": "#E5E5E5",
                "combobox_dropdown_fg": "#F0F0F0",
            }
        }

        # --- Audio Stream Attributes ---
        self.input_stream = self.output_stream = None
        self.audio_queue = queue.Queue()
        self.play_buffer = np.array([], dtype=np.float32)
        self.device_dict = {}
        self.is_running = False
        self.input_samplerate = 48000
        self.output_samplerate = 48000
        self.eq_filter_state = None
        self.is_closing = False # <-- Add this line
        self.themeable_widgets = [] # To hold widgets that need color updates

        # --- Main Layout ---
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.root_frame = ctk.CTkFrame(self, fg_color=self.colors["dark"]["main_frame_bg"], corner_radius=18)
        self.root_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        self.root_frame.grid_columnconfigure(0, weight=1)
        self.root_frame.grid_rowconfigure(1, weight=1)

        # --- Page Containers ---
        self.main_page_frame = ctk.CTkFrame(self.root_frame, fg_color="transparent")
        self.main_page_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.main_page_frame.grid_columnconfigure(0, weight=1)
        self.main_page_frame.grid_rowconfigure(2, weight=1)

        self.settings_page_frame = ctk.CTkFrame(self.root_frame, fg_color="transparent")

        # --- Initialize UI Pages ---
        self.create_top_bar()
        self.create_main_page()
        self.create_settings_page()

        # --- Final Setup ---
        os.makedirs(self.PRESETS_DIR, exist_ok=True)
        self.populate_device_lists()
        self.update_preset_list()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    #=========================================================================
    # region: UI CREATION & PAGE SWITCHING
    #=========================================================================
    def create_top_bar(self):
        self.top_bar_frame = ctk.CTkFrame(self.root_frame, fg_color="transparent")
        self.top_bar_frame.grid(row=0, column=0, padx=18, pady=(18, 10), sticky="ew")

        self.refresh_btn = ctk.CTkButton(self.top_bar_frame, text="⟳ Refresh Devices", command=self.refresh_devices, fg_color="#00AEEF", text_color="#FFFFFF", corner_radius=16)
        self.refresh_btn.pack(side="left")

        self.fullscreen_btn = ctk.CTkButton(self.top_bar_frame, text="Fullscreen", command=self.toggle_fullscreen, fg_color="#00AEEF", text_color="#FFFFFF", corner_radius=16)
        self.fullscreen_btn.pack(side="right")
        
        self.settings_btn = ctk.CTkButton(self.top_bar_frame, text="Settings", command=self.show_settings_page, width=100, fg_color="#00AEEF", text_color="#FFFFFF", corner_radius=16)
        self.settings_btn.pack(side="right", padx=10)

    def create_main_page(self):
        device_frame = ctk.CTkFrame(self.main_page_frame, fg_color="transparent")
        device_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        device_frame.grid_columnconfigure((0, 1), weight=1)
        
        mode = ctk.get_appearance_mode().lower()
        if mode not in self.colors: mode = "dark" # Fallback
        colors = self.colors[mode]

        self.input_device_label = ctk.CTkLabel(device_frame, text="Input Device", font=ctk.CTkFont(size=14, weight="bold"), text_color=colors["text_accent"])
        self.input_device_label.grid(row=0, column=0, sticky="w")
        self.input_var = ctk.StringVar()
        self.input_menu = ctk.CTkComboBox(device_frame, variable=self.input_var, state="readonly", height=38, border_width=0, corner_radius=18, fg_color=colors["combobox_fg"], button_color="#00AEEF", dropdown_fg_color=colors["combobox_dropdown_fg"], dropdown_text_color=colors["text_accent"], text_color=colors["text_accent"])
        self.input_menu.grid(row=1, column=0, sticky="ew", padx=(0, 5))

        self.output_device_label = ctk.CTkLabel(device_frame, text="Output Device", font=ctk.CTkFont(size=14, weight="bold"), text_color=colors["text_accent"])
        self.output_device_label.grid(row=0, column=1, sticky="w", padx=(5, 0))
        self.output_var = ctk.StringVar()
        self.output_menu = ctk.CTkComboBox(device_frame, variable=self.output_var, state="readonly", height=38, border_width=0, corner_radius=18, fg_color=colors["combobox_fg"], button_color="#00AEEF", dropdown_fg_color=colors["combobox_dropdown_fg"], dropdown_text_color=colors["text_accent"], text_color=colors["text_accent"])
        self.output_menu.grid(row=1, column=1, sticky="ew", padx=(5, 0))
        
        self.button_canvas = tkinter.Canvas(self.main_page_frame, width=200, height=200, bg=colors["main_frame_bg"], highlightthickness=0)
        self.button_canvas.grid(row=1, column=0, pady=20)
        self.draw_circular_button()
        self.button_canvas.bind("<Button-1>", lambda event: self.toggle_stream())
        self.button_canvas.bind("<Enter>", lambda event: self.draw_circular_button(hover=True))
        self.button_canvas.bind("<Leave>", lambda event: self.draw_circular_button(hover=False))

        self.visualizer = AudioVisualizer(self.main_page_frame, self.colors)
        self.visualizer.grid(row=2, column=0, padx=10, pady=10, sticky="nsew")

        self.volume_frame = ctk.CTkFrame(self.main_page_frame, fg_color="transparent")
        self.volume_frame.grid(row=3, column=0, padx=18, pady=(0, 20), sticky="ew")
        self.volume_frame.grid_columnconfigure(0, weight=1)
        self.gain_var = tkinter.DoubleVar(value=1.0)
        self.volume_slider = ctk.CTkSlider(self.volume_frame, from_=0.0, to=1.5, variable=self.gain_var, progress_color="#00AEEF", button_color="#00AEEF", fg_color=colors["combobox_fg"])
        self.volume_slider.grid(row=0, column=0, padx=10, sticky="ew")
        self.percent_label = ctk.CTkLabel(self.volume_frame, text="100%", font=ctk.CTkFont(size=14, weight="bold"), text_color=colors["text_accent"], width=50)
        self.percent_label.grid(row=0, column=1, padx=(0, 5))
        self.gain_var.trace_add("write", self.update_percent_label)

    def create_settings_page(self):
        self.settings_page_frame.grid_columnconfigure(1, weight=1)
        self.settings_page_frame.grid_rowconfigure(0, weight=1)

        side_panel = ctk.CTkFrame(self.settings_page_frame, corner_radius=0)
        side_panel.grid(row=0, column=0, sticky="nsw")
        
        ctk.CTkButton(side_panel, text="⬅️ Back", command=self.show_main_page, width=140).pack(pady=10, padx=10)
        
        self.settings_title_label = ctk.CTkLabel(side_panel, text="Settings", font=ctk.CTkFont(size=16, weight="bold"))
        self.settings_title_label.pack(pady=10)
        self.themeable_widgets.append(self.settings_title_label) # Add to theme list
        
        self.side_panel_audio_btn = ctk.CTkButton(side_panel, text="Audio", command=lambda: self.show_settings_frame("audio"), corner_radius=0, fg_color="transparent", anchor="w")
        self.side_panel_audio_btn.pack(fill="x", padx=5)
        self.themeable_widgets.append(self.side_panel_audio_btn)

        self.side_panel_appearance_btn = ctk.CTkButton(side_panel, text="Appearance", command=lambda: self.show_settings_frame("appearance"), corner_radius=0, fg_color="transparent", anchor="w")
        self.side_panel_appearance_btn.pack(fill="x", padx=5)
        self.themeable_widgets.append(self.side_panel_appearance_btn)

        self.side_panel_presets_btn = ctk.CTkButton(side_panel, text="Presets", command=lambda: self.show_settings_frame("presets"), corner_radius=0, fg_color="transparent", anchor="w")
        self.side_panel_presets_btn.pack(fill="x", padx=5)
        self.themeable_widgets.append(self.side_panel_presets_btn)

        self.side_panel_about_btn = ctk.CTkButton(side_panel, text="About", command=lambda: self.show_settings_frame("about"), corner_radius=0, fg_color="transparent", anchor="w")
        self.side_panel_about_btn.pack(fill="x", padx=5)
        self.themeable_widgets.append(self.side_panel_about_btn)

        content_area = ctk.CTkFrame(self.settings_page_frame, fg_color="transparent")
        content_area.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        content_area.grid_columnconfigure(0, weight=1)
        content_area.grid_rowconfigure(0, weight=1)

        self.settings_frames = {}
        self.settings_frames["audio"] = self.create_audio_settings(content_area)
        self.settings_frames["appearance"] = self.create_appearance_settings(content_area)
        self.settings_frames["presets"] = self.create_presets_settings(content_area)
        self.settings_frames["about"] = self.create_about_page(content_area)

        for frame in self.settings_frames.values():
            frame.grid_forget()

    def show_main_page(self):
        self.settings_page_frame.grid_forget()
        self.main_page_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.set_ui_state(not self.is_running)

    def show_settings_page(self):
        self.main_page_frame.grid_forget()
        self.settings_page_frame.grid(row=1, column=0, sticky="nsew")
        self.show_settings_frame("audio")
        self.settings_btn.configure(state="disabled")
        self.refresh_btn.configure(state="disabled")

    def show_settings_frame(self, name):
        for frame_name, frame in self.settings_frames.items():
            if frame_name == name:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_forget()

    def update_ui_colors(self, mode):
        mode = mode.lower()
        if mode not in self.colors: mode = "dark"
        colors = self.colors[mode]

        self.configure(bg=colors["root_bg"])
        self.root_frame.configure(fg_color=colors["main_frame_bg"])
        self.button_canvas.configure(bg=colors["main_frame_bg"])
        
        self.input_device_label.configure(text_color=colors["text_accent"])
        self.output_device_label.configure(text_color=colors["text_accent"])
        self.input_menu.configure(fg_color=colors["combobox_fg"], dropdown_fg_color=colors["combobox_dropdown_fg"], text_color=colors["text_accent"], dropdown_text_color=colors["text_accent"])
        self.output_menu.configure(fg_color=colors["combobox_fg"], dropdown_fg_color=colors["combobox_dropdown_fg"], text_color=colors["text_accent"], dropdown_text_color=colors["text_accent"])
        self.volume_slider.configure(fg_color=colors["combobox_fg"])
        self.percent_label.configure(text_color=colors["text_accent"])
        
        for widget in self.themeable_widgets:
            widget.configure(text_color=colors["text"])

        self.visualizer.update_colors(colors)
        self.draw_circular_button()

    def set_and_update_theme(self, mode):
        ctk.set_appearance_mode(mode)
        self.update_ui_colors(mode)
    #endregion
    
    #=========================================================================
    # region: SETTINGS FRAME CREATION
    #=========================================================================
    def create_audio_settings(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.columnconfigure(0, weight=1)
        
        label = ctk.CTkLabel(frame, text="Audio Processing", font=ctk.CTkFont(size=20, weight="bold"))
        label.pack(pady=10, anchor="w")
        self.themeable_widgets.append(label)

        buffer_frame = ctk.CTkFrame(frame)
        buffer_frame.pack(expand=True, fill="x", padx=5, pady=5)
        buffer_frame.grid_columnconfigure(1, weight=1)
        label = ctk.CTkLabel(buffer_frame, text="Buffer Latency", font=ctk.CTkFont(weight="bold"))
        label.grid(row=0, column=0, padx=10, pady=(5,0), sticky="w")
        self.themeable_widgets.append(label)

        self.buffer_mode_var = ctk.StringVar(value="Balanced")
        ctk.CTkSegmentedButton(buffer_frame, values=["Low", "Balanced", "Safe"], variable=self.buffer_mode_var, command=self.set_buffer_from_mode).grid(row=1, column=0, columnspan=3, padx=5, pady=5, sticky="ew")
        self.buffer_power_var = tkinter.IntVar(value=int(math.log2(self.INITIAL_BUFFER_SIZE)))
        self.buffer_slider = ctk.CTkSlider(buffer_frame, from_=8, to=12, number_of_steps=4, variable=self.buffer_power_var, command=self.update_buffer_label)
        self.buffer_slider.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky="ew")
        self.buffer_label = ctk.CTkLabel(buffer_frame, text=f"{self.INITIAL_BUFFER_SIZE} samples", width=100)
        self.buffer_label.grid(row=2, column=2, padx=5, pady=5)
        self.themeable_widgets.append(self.buffer_label)

        effects_frame = ctk.CTkFrame(frame)
        effects_frame.pack(expand=True, fill="x", padx=5, pady=5)
        effects_frame.grid_columnconfigure(1, weight=1)
        
        self.noise_gate_var = ctk.BooleanVar(value=False)
        sw = ctk.CTkSwitch(effects_frame, text="Noise Gate 🎙️", variable=self.noise_gate_var)
        sw.grid(row=0, column=0, padx=10, pady=10)
        self.themeable_widgets.append(sw)

        self.noise_gate_threshold_var = ctk.DoubleVar(value=-50.0)
        ctk.CTkSlider(effects_frame, from_=-60, to=-20, variable=self.noise_gate_threshold_var).grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        
        self.compressor_var = ctk.BooleanVar(value=False)
        sw = ctk.CTkSwitch(effects_frame, text="Compressor", variable=self.compressor_var)
        sw.grid(row=1, column=0, padx=10, pady=10)
        self.themeable_widgets.append(sw)

        self.compressor_ratio_var = ctk.DoubleVar(value=2.0)
        ctk.CTkSlider(effects_frame, from_=1, to=10, variable=self.compressor_ratio_var).grid(row=1, column=1, padx=10, pady=10, sticky="ew")
        
        self.eq_var = ctk.BooleanVar(value=False)
        sw = ctk.CTkSwitch(effects_frame, text="Equalizer 🎚️", variable=self.eq_var)
        sw.grid(row=2, column=0, padx=10, pady=10)
        self.themeable_widgets.append(sw)

        eq_frame = ctk.CTkFrame(effects_frame)
        eq_frame.grid(row=2, column=1, padx=10, pady=10)
        self.eq_bass_var = ctk.DoubleVar(value=0.0)
        self.eq_mids_var = ctk.DoubleVar(value=0.0)
        self.eq_treble_var = ctk.DoubleVar(value=0.0)
        
        label = ctk.CTkLabel(eq_frame, text="Bass"); label.pack(); self.themeable_widgets.append(label)
        ctk.CTkSlider(eq_frame, from_=-12, to=12, variable=self.eq_bass_var).pack(pady=(0,5))
        label = ctk.CTkLabel(eq_frame, text="Mids"); label.pack(); self.themeable_widgets.append(label)
        ctk.CTkSlider(eq_frame, from_=-12, to=12, variable=self.eq_mids_var).pack(pady=(0,5))
        label = ctk.CTkLabel(eq_frame, text="Treble"); label.pack(); self.themeable_widgets.append(label)
        ctk.CTkSlider(eq_frame, from_=-12, to=12, variable=self.eq_treble_var).pack()

        return frame

    def create_appearance_settings(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        label = ctk.CTkLabel(frame, text="Appearance", font=ctk.CTkFont(size=20, weight="bold"))
        label.pack(pady=20, anchor="w")
        self.themeable_widgets.append(label)
        
        theme_frame = ctk.CTkFrame(frame)
        theme_frame.pack(fill="x", padx=5, pady=5)
        
        label = ctk.CTkLabel(theme_frame, text="Theme 🎨")
        label.pack(side="left", padx=10)
        self.themeable_widgets.append(label)
        
        self.theme_var = ctk.StringVar(value="Dark")
        ctk.CTkComboBox(theme_frame, values=["Dark", "Light"], variable=self.theme_var, command=self.set_and_update_theme).pack(side="left", pady=5)
        return frame

    def create_presets_settings(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        label = ctk.CTkLabel(frame, text="Configuration Presets", font=ctk.CTkFont(size=20, weight="bold"))
        label.pack(pady=20, anchor="w")
        self.themeable_widgets.append(label)
        
        preset_frame = ctk.CTkFrame(frame)
        preset_frame.pack(fill="x", padx=5, pady=5)
        
        self.preset_var = ctk.StringVar()
        self.preset_menu = ctk.CTkComboBox(preset_frame, variable=self.preset_var, width=250)
        self.preset_menu.pack(side="left", pady=5, padx=10, expand=True, fill="x")
        
        ctk.CTkButton(preset_frame, text="Load", command=lambda: self.load_preset(self.preset_var.get())).pack(side="left", padx=5)
        ctk.CTkButton(preset_frame, text="Save", command=self.save_preset).pack(side="left", padx=5)
        return frame
    
    def create_about_page(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        
        widgets = [
            ctk.CTkLabel(frame, text="Pro Audio Router", font=ctk.CTkFont(size=28, weight="bold")),
            ctk.CTkLabel(frame, text="Version 1.0.0", font=ctk.CTkFont(size=14)),
            ctk.CTkLabel(frame, text="Developed by Yash Ekhande", font=ctk.CTkFont(size=16)),
            ctk.CTkLabel(frame, text="A real-time audio routing application with built-in effects like noise gate, compressor, and a 3-band equalizer.", wraplength=400),
            ctk.CTkLabel(frame, text="© 2025 Yash Ekhande. All rights reserved.", font=ctk.CTkFont(size=12))
        ]

        widgets[0].pack(pady=(10, 5))
        widgets[1].pack(pady=(0, 20))
        widgets[2].pack(pady=10)
        widgets[3].pack(pady=10)
        widgets[4].pack(pady=(20, 10), side="bottom")

        self.themeable_widgets.extend(widgets)
        return frame

    # endregion
    
    #=========================================================================
    # region: AUDIO PROCESSING & STREAMING
    #=========================================================================
    def process_audio_chunk(self, chunk):
        if self.noise_gate_var.get():
            threshold_db = self.noise_gate_threshold_var.get()
            threshold_amp = 10**(threshold_db / 20)
            rms = np.sqrt(np.mean(chunk**2))
            if rms < threshold_amp: chunk[:] = 0

        if self.compressor_var.get():
            ratio = self.compressor_ratio_var.get()
            threshold = 0.1
            above_thresh = np.abs(chunk) > threshold
            chunk[above_thresh] = np.sign(chunk[above_thresh]) * (threshold + ((np.abs(chunk[above_thresh]) - threshold) / ratio))
            
        if self.eq_var.get() and self.eq_filter_state is not None:
            chunk, self.eq_filter_state = sosfilt(self.eq_sos, chunk, zi=self.eq_filter_state)

        chunk *= self.gain_var.get()
        return chunk

    def start_streams(self):
        try:
            input_id = self.device_dict[self.input_var.get()]
            output_id = self.device_dict[self.output_var.get()]
            current_buffer_size = 2**self.buffer_power_var.get()
            input_info, output_info = sd.query_devices(input_id), sd.query_devices(output_id)
            self.input_samplerate = int(input_info['default_samplerate'])
            self.output_samplerate = int(output_info['default_samplerate'])

            self.create_eq_filters()
            self.input_stream = sd.InputStream(device=input_id, samplerate=self.input_samplerate, channels=1, callback=self.input_audio_callback, blocksize=current_buffer_size, latency='low')
            self.output_stream = sd.OutputStream(device=output_id, samplerate=self.output_samplerate, channels=1, callback=self.output_audio_callback, blocksize=current_buffer_size, latency='low')
            
            self.input_stream.start(); self.output_stream.start()
            self.is_running = True
            self.set_ui_state(False)
        except Exception as e:
            logging.error(f"Error starting stream: {e}")
            self.stop_streams()

    def stop_streams(self):
        if self.input_stream: self.input_stream.stop(); self.input_stream.close()
        if self.output_stream: self.output_stream.stop(); self.output_stream.close(ignore_errors=True)
        self.input_stream = self.output_stream = None
        self.play_buffer = np.array([], dtype=np.float32)
        with self.audio_queue.mutex: self.audio_queue.queue.clear()
        self.is_running = False
        self.set_ui_state(True)
        self.visualizer.update_waveform(np.zeros(self.visualizer.plot_size))

    def input_audio_callback(self, indata, frames, time, status):
        if status: logging.warning(f"Input status: {status}")
        if self.input_samplerate != self.output_samplerate:
            resample_ratio = self.output_samplerate / self.input_samplerate
            num_samples = int(len(indata) * resample_ratio)
            resampled_data = resample(indata, num_samples)
            self.audio_queue.put(resampled_data[:, 0])
        else:
            self.audio_queue.put(indata[:, 0])

    def output_audio_callback(self, outdata, frames, time, status):
        if status:
            logging.warning(f"Output status: {status}")

        while len(self.play_buffer) < frames:
            try:
                data = self.audio_queue.get_nowait()
                self.play_buffer = np.concatenate((self.play_buffer, data))
            except queue.Empty:
                logging.warning("Buffer underrun: Not enough data in the queue.")
                chunk = self.play_buffer.copy()
                self.play_buffer = np.array([], dtype=np.float32)
                processed_chunk = self.process_audio_chunk(chunk)
                outdata.fill(0)
                outdata[:len(processed_chunk), 0] = processed_chunk
                return

        chunk_to_play = self.play_buffer[:frames]
        self.play_buffer = self.play_buffer[frames:]

        processed_chunk = self.process_audio_chunk(chunk_to_play)
        outdata[:, 0] = processed_chunk

        # Only update the visualizer if the app is NOT closing
        if not self.is_closing:
            self.after(0, self.visualizer.update_waveform, outdata[:, 0])
    #endregion
    
    #=========================================================================
    # region: HELPERS & CALLBACKS
    #=========================================================================
    def create_eq_filters(self):
        fs = self.output_samplerate
        if fs == 0: return

        def design_biquad_sos(filter_type, f0, db_gain, Q):
            A = 10**(db_gain / 40.0)
            w0 = 2 * np.pi * f0 / fs
            cos_w0 = np.cos(w0)
            sin_w0 = np.sin(w0)
            alpha = sin_w0 / (2.0 * Q)

            if filter_type == 'lowshelf':
                b0 = A * ((A + 1) - (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha); b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0); b2 = A * ((A + 1) - (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha)
                a0 = (A + 1) + (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha; a1 = -2 * ((A - 1) + (A + 1) * cos_w0); a2 = (A + 1) + (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha
            elif filter_type == 'peak':
                b0 = 1 + alpha * A; b1 = -2 * cos_w0; b2 = 1 - alpha * A
                a0 = 1 + alpha / A; a1 = -2 * cos_w0; a2 = 1 - alpha / A
            elif filter_type == 'highshelf':
                b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha); b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0); b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha)
                a0 = (A + 1) - (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha; a1 = 2 * ((A - 1) - (A + 1) * cos_w0); a2 = (A + 1) - (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha
            else: return np.array([1, 0, 0, 1, 0, 0])
            return np.array([b0/a0, b1/a0, b2/a0, 1, a1/a0, a2/a0])

        sos_bass = design_biquad_sos('lowshelf', 120, self.eq_bass_var.get(), Q=0.707)
        sos_mids = design_biquad_sos('peak', 1000, self.eq_mids_var.get(), Q=1.0)
        sos_treble = design_biquad_sos('highshelf', 6000, self.eq_treble_var.get(), Q=0.707)
        
        self.eq_sos = np.vstack([sos_bass, sos_mids, sos_treble])
        self.eq_filter_state = sosfilt_zi(self.eq_sos)
        
    def save_preset(self):
        dialog = ctk.CTkInputDialog(text="Enter preset name:", title="Save Preset")
        preset_name = dialog.get_input()
        if not preset_name: return
        settings = { "buffer_power": self.buffer_power_var.get(), "gain": self.gain_var.get(), "noise_gate_on": self.noise_gate_var.get(), "noise_gate_db": self.noise_gate_threshold_var.get(), "compressor_on": self.compressor_var.get(), "compressor_ratio": self.compressor_ratio_var.get(), "eq_on": self.eq_var.get(), "eq_bass": self.eq_bass_var.get(), "eq_mids": self.eq_mids_var.get(), "eq_treble": self.eq_treble_var.get(), "theme": self.theme_var.get() }
        with open(os.path.join(self.PRESETS_DIR, f"{preset_name}.json"), 'w') as f: json.dump(settings, f, indent=4)
        self.update_preset_list()
        self.preset_var.set(f"{preset_name}.json")
        
    def load_preset(self, preset_file=None):
        if not preset_file: return
        filepath = os.path.join(self.PRESETS_DIR, preset_file)
        if not os.path.exists(filepath): return
        with open(filepath, 'r') as f: settings = json.load(f)
        self.buffer_power_var.set(settings.get("buffer_power", 10)); self.update_buffer_label(self.buffer_power_var.get())
        self.gain_var.set(settings.get("gain", 1.0)); self.noise_gate_var.set(settings.get("noise_gate_on", False)); self.noise_gate_threshold_var.set(settings.get("noise_gate_db", -50.0)); self.compressor_var.set(settings.get("compressor_on", False)); self.compressor_ratio_var.set(settings.get("compressor_ratio", 2.0)); self.eq_var.set(settings.get("eq_on", False)); self.eq_bass_var.set(settings.get("eq_bass", 0.0)); self.eq_mids_var.set(settings.get("eq_mids", 0.0)); self.eq_treble_var.set(settings.get("eq_treble", 0.0)); self.theme_var.set(settings.get("theme", "Dark")); self.set_and_update_theme(self.theme_var.get())
        
    def update_preset_list(self):
        presets = [f for f in os.listdir(self.PRESETS_DIR) if f.endswith('.json')]
        self.preset_menu.configure(values=presets)
        if presets: self.preset_var.set(presets[0])
        else: self.preset_var.set("")

    def set_ui_state(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        self.draw_circular_button()
        for widget in [self.input_menu, self.output_menu, self.refresh_btn, self.settings_btn]: widget.configure(state="readonly" if isinstance(widget, ctk.CTkComboBox) and enabled else state)
        
    def update_buffer_label(self, power_value): self.buffer_label.configure(text=f"{2**int(power_value)} samples")
    def set_buffer_from_mode(self, mode):
        power = {"Low": 9, "Balanced": 10, "Safe": 11}.get(mode, 10)
        self.buffer_power_var.set(power)
        self.update_buffer_label(power)

    def draw_circular_button(self, hover=False):
        self.button_canvas.delete("all")
        cx, cy, radius = 100, 100, 80
        mode = ctk.get_appearance_mode().lower()
        if mode not in self.colors: mode = "dark"
        color = "#D32F2F" if self.is_running else ("#00AEEF" if hover else self.colors[mode]["button_normal_bg"])
        text, glow_color = ("Stop", "#E57373") if self.is_running else ("Start", "#00AEEF")
        if hover or self.is_running:
            for i in range(40, 0, -2):
                alpha = (0.4 if hover else 0.18) * (i / 40)
                try: r, g, b = self.winfo_rgb(glow_color); glow_hex = f'#{int(r/256*alpha):02x}{int(g/256*alpha):02x}{int(b/256*alpha):02x}'
                except: glow_hex = glow_color
                self.button_canvas.create_oval(cx-radius-i, cy-radius-i, cx+radius+i, cy+radius+i, fill=glow_hex, outline="")
        self.button_canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius, fill=color, outline=glow_color, width=3)
        self.button_canvas.create_text(cx, cy, text=text, fill="white", font=("Arial", 24, "bold"))
        
    def populate_device_lists(self):
        try:
            sd._terminate(); sd._initialize()
            devices = sd.query_devices()
            self.device_dict = {f"{i}: {device['name']}": i for i, device in enumerate(devices)}
            input_devices = [name for name, i in self.device_dict.items() if devices[i]['max_input_channels'] > 0]
            output_devices = [name for name, i in self.device_dict.items() if devices[i]['max_output_channels'] > 0]
            self.input_menu.configure(values=input_devices); self.output_menu.configure(values=output_devices)
            default_input_idx, default_output_idx = sd.default.device
            if default_input_idx != -1:
                default_input_name = f"{default_input_idx}: {devices[default_input_idx]['name']}"
                if default_input_name in input_devices: self.input_menu.set(default_input_name)
            elif input_devices: self.input_menu.set(input_devices[0])
            if default_output_idx != -1:
                default_output_name = f"{default_output_idx}: {devices[default_output_idx]['name']}"
                if default_output_name in output_devices: self.output_menu.set(default_output_name)
            elif output_devices: self.output_menu.set(output_devices[0])
        except Exception as e: logging.error(f"Could not populate audio devices: {e}")
        
    def refresh_devices(self):
        current_input, current_output = self.input_var.get(), self.output_var.get()
        self.populate_device_lists()
        input_devices, output_devices = self.input_menu.cget("values"), self.output_menu.cget("values")
        if current_input in input_devices: self.input_menu.set(current_input)
        if current_output in output_devices: self.output_menu.set(current_output)

    def toggle_stream(self):
        if self.is_running: self.stop_streams()
        else: self.start_streams()

    def toggle_fullscreen(self): self.attributes("-fullscreen", not self.attributes("-fullscreen"))
    def update_percent_label(self, *args): self.percent_label.configure(text=f"{int(self.gain_var.get() * 100)}%")
    def on_closing(self):
        # Prevent shutdown commands from running multiple times
        if self.is_closing:
            return
        self.is_closing = True

        print("Closing: Stopping audio streams...")
        self.stop_streams()

        # Explicitly stop the Tkinter mainloop and destroy the window
        print("Quitting mainloop and destroying window...")
        self.quit()
        self.destroy()

        # Force the Python process to exit with a success code (0)
        print("Exiting process.")
        sys.exit(0)

    # ...existing code...

    def output_audio_callback(self, outdata, frames, time, status):
        if status:
            logging.warning(f"Output status: {status}")

        while len(self.play_buffer) < frames:
            try:
                data = self.audio_queue.get_nowait()
                self.play_buffer = np.concatenate((self.play_buffer, data))
            except queue.Empty:
                logging.warning("Buffer underrun: Not enough data in the queue.")
                chunk = self.play_buffer.copy()
                self.play_buffer = np.array([], dtype=np.float32)
                processed_chunk = self.process_audio_chunk(chunk)
                outdata.fill(0)
                outdata[:len(processed_chunk), 0] = processed_chunk
                return

        chunk_to_play = self.play_buffer[:frames]
        self.play_buffer = self.play_buffer[frames:]

        processed_chunk = self.process_audio_chunk(chunk_to_play)
        outdata[:, 0] = processed_chunk

        # Only update the visualizer if the app is NOT closing
        if not self.is_closing:
            self.after(0, self.visualizer.update_waveform, outdata[:, 0])
# ...existing code...
class AudioVisualizer(ctk.CTkFrame):
    def __init__(self, master, colors_dict):
        super().__init__(master, fg_color="transparent")
        self.colors_dict = colors_dict
        self.grid_columnconfigure(0, weight=1); self.grid_rowconfigure(0, weight=1)
        
        self.plot_size = 2048
        self.x_data = np.linspace(-1, 1, self.plot_size)
        
        self.init_plot()
        
    def init_plot(self):
        mode = ctk.get_appearance_mode().lower()
        if mode not in self.colors_dict: mode = "dark"
        colors = self.colors_dict[mode]

        self.fig = Figure(figsize=(5, 2), dpi=100, facecolor=colors["visualizer_bg"])
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.ax.set_facecolor(colors["visualizer_ax_bg"])
        
        for spine in self.ax.spines.values(): spine.set_visible(False)
        self.ax.get_xaxis().set_visible(False); self.ax.get_yaxis().set_visible(False)
        
        self.ax.set_xlim(-1, 1)
        
        self.line, = self.ax.plot(self.x_data, np.zeros(self.plot_size), lw=1.5, color='#00AEEF')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        
    def update_colors(self, colors):
        self.fig.set_facecolor(colors["visualizer_bg"])
        self.ax.set_facecolor(colors["visualizer_ax_bg"])
        self.canvas.draw()

    def update_waveform(self, data):
        # If the incoming data length is different from the plot size,
        # resample it to stretch or shrink it to the full width.
        if len(data) != self.plot_size:
            plot_data = resample(data, self.plot_size)
        else:
            plot_data = data
            
        max_val = np.max(np.abs(plot_data))
        scaled_data = plot_data / max_val if max_val > 0 else plot_data
        
        self.line.set_ydata(scaled_data)
        self.ax.set_ylim(-1.1, 1.1)
        self.canvas.draw_idle()

if __name__ == "__main__":
    app = ProAudioApp()
    app.mainloop()
if __name__ == "__main__":
    app = ProAudioApp()
    app.mainloop()
