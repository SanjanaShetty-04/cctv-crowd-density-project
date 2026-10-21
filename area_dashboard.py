import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import os
import json


# ============================================================
# CAMERA CONFIGURATION
# ============================================================

CONFIG_FILE = "camera_config.json"


def load_camera_config(camera_name):

    if not os.path.exists(CONFIG_FILE):
        return None

    try:
        with open(CONFIG_FILE, "r") as file:
            configs = json.load(file)

        return configs.get(camera_name)

    except Exception:
        return None


def save_camera_config(
    camera_name,
    row1_area,
    row2_area,
    row3_area
):

    configs = {}

    if os.path.exists(CONFIG_FILE):

        try:
            with open(CONFIG_FILE, "r") as file:
                configs = json.load(file)

        except Exception:
            configs = {}

    configs[camera_name] = {
        "row1_area": row1_area,
        "row2_area": row2_area,
        "row3_area": row3_area
    }

    with open(CONFIG_FILE, "w") as file:

        json.dump(
            configs,
            file,
            indent=4
        )


# ============================================================
# DASHBOARD
# ============================================================

class AreaDashboard:

    def __init__(
        self,
        video_path,
        callback
    ):

        self.video_path = video_path
        self.callback = callback

        self.root = tk.Tk()

        self.root.title(
            "Crowd Density Analysis Dashboard"
        )

        self.root.geometry(
            "1500x900"
        )

        self.root.minsize(
            1200,
            750
        )

        self.root.configure(
            bg="#111827"
        )

        self.processing = False

        self.current_image = None

        self.setup_style()

        self.create_interface()

        self.load_saved_configuration()


    # ========================================================
    # STYLE
    # ========================================================

    def setup_style(self):

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "TButton",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            padding=8
        )

        style.configure(
            "TLabel",
            background="#111827",
            foreground="white"
        )


    # ========================================================
    # MAIN INTERFACE
    # ========================================================

    def create_interface(self):

        # ====================================================
        # HEADER
        # ====================================================

        header = tk.Frame(
            self.root,
            bg="#111827"
        )

        header.pack(
            fill="x",
            padx=20,
            pady=(12, 4)
        )

        title = tk.Label(
            header,
            text="CROWD DENSITY ANALYSIS",
            font=(
                "Segoe UI",
                22,
                "bold"
            ),
            bg="#111827",
            fg="white"
        )

        title.pack(
            side="left"
        )

        self.status_value = tk.Label(
            header,
            text="Configure areas and click SAVE & START",
            font=(
                "Segoe UI",
                11
            ),
            bg="#111827",
            fg="#9CA3AF"
        )

        self.status_value.pack(
            side="right",
            padx=10
        )


        # ====================================================
        # COMPACT AREA CONFIGURATION
        # ====================================================

        area_container = tk.Frame(
            self.root,
            bg="#1F2937"
        )

        area_container.pack(
            fill="x",
            padx=20,
            pady=(5, 8)
        )


        # ----------------------------------------------------
        # TITLE
        # ----------------------------------------------------

        area_title = tk.Label(
            area_container,
            text="CAMERA AREA CONFIGURATION",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            bg="#1F2937",
            fg="white"
        )

        area_title.pack(
            pady=(7, 4)
        )


        # ----------------------------------------------------
        # COMPACT ROW
        # ----------------------------------------------------

        area_row = tk.Frame(
            area_container,
            bg="#1F2937"
        )

        area_row.pack(
            fill="x",
            padx=12,
            pady=(0, 7)
        )


        # ----------------------------------------------------
        # ROW 1
        # ----------------------------------------------------

        row1_card = tk.Frame(
            area_row,
            bg="#263548"
        )

        row1_card.pack(
            side="left",
            fill="x",
            expand=True,
            padx=4
        )

        tk.Label(
            row1_card,
            text="ROW 1",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="#60A5FA"
        ).pack(
            side="left",
            padx=(10, 5),
            pady=7
        )

        self.row1_entry = tk.Entry(
            row1_card,
            font=(
                "Segoe UI",
                10
            ),
            justify="center",
            bg="#111827",
            fg="white",
            insertbackground="white",
            relief="flat",
            width=12
        )

        self.row1_entry.pack(
            side="left",
            padx=(0, 10),
            pady=6
        )


        # ----------------------------------------------------
        # ROW 2
        # ----------------------------------------------------

        row2_card = tk.Frame(
            area_row,
            bg="#263548"
        )

        row2_card.pack(
            side="left",
            fill="x",
            expand=True,
            padx=4
        )

        tk.Label(
            row2_card,
            text="ROW 2",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="#FBBF24"
        ).pack(
            side="left",
            padx=(10, 5),
            pady=7
        )

        self.row2_entry = tk.Entry(
            row2_card,
            font=(
                "Segoe UI",
                10
            ),
            justify="center",
            bg="#111827",
            fg="white",
            insertbackground="white",
            relief="flat",
            width=12
        )

        self.row2_entry.pack(
            side="left",
            padx=(0, 10),
            pady=6
        )


        # ----------------------------------------------------
        # ROW 3
        # ----------------------------------------------------

        row3_card = tk.Frame(
            area_row,
            bg="#263548"
        )

        row3_card.pack(
            side="left",
            fill="x",
            expand=True,
            padx=4
        )

        tk.Label(
            row3_card,
            text="ROW 3",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="#F87171"
        ).pack(
            side="left",
            padx=(10, 5),
            pady=7
        )

        self.row3_entry = tk.Entry(
            row3_card,
            font=(
                "Segoe UI",
                10
            ),
            justify="center",
            bg="#111827",
            fg="white",
            insertbackground="white",
            relief="flat",
            width=12
        )

        self.row3_entry.pack(
            side="left",
            padx=(0, 10),
            pady=6
        )


        # ====================================================
        # SAVE AND START BUTTON
        # ====================================================

        self.start_button = tk.Button(
            area_container,
            text="SAVE AND START",
            command=self.save_and_start,
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            activeforeground="white",
            relief="flat",
            padx=20,
            pady=5,
            cursor="hand2"
        )

        self.start_button.pack(
            pady=(0, 8)
        )


        # ====================================================
        # MAIN CONTENT
        # ====================================================

        content = tk.Frame(
            self.root,
            bg="#111827"
        )

        content.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=(0, 15)
        )


        # ====================================================
        # VIDEO PANEL
        # ====================================================

        video_panel = tk.Frame(
            content,
            bg="#1F2937"
        )

        video_panel.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 8)
        )


        tk.Label(
            video_panel,
            text="LIVE VIDEO ANALYSIS",
            font=(
                "Segoe UI",
                13,
                "bold"
            ),
            bg="#1F2937",
            fg="white"
        ).pack(
            pady=(8, 5)
        )


        self.video_display = tk.Label(
            video_panel,
            text="Video will appear here",
            font=(
                "Segoe UI",
                14
            ),
            bg="#0B1120",
            fg="#6B7280"
        )

        self.video_display.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=(0, 10)
        )


        # ====================================================
        # ANALYSIS PANEL
        # ====================================================

        analysis_panel = tk.Frame(
            content,
            bg="#1F2937",
            width=320
        )

        analysis_panel.pack(
            side="right",
            fill="y",
            padx=(8, 0)
        )

        analysis_panel.pack_propagate(
            False
        )


        tk.Label(
            analysis_panel,
            text="LIVE ANALYSIS",
            font=(
                "Segoe UI",
                16,
                "bold"
            ),
            bg="#1F2937",
            fg="white"
        ).pack(
            pady=(15, 15)
        )


        # ====================================================
        # CURRENT COUNT
        # ====================================================

        count_card = tk.Frame(
            analysis_panel,
            bg="#263548"
        )

        count_card.pack(
            fill="x",
            padx=15,
            pady=5
        )


        tk.Label(
            count_card,
            text="CURRENT CROWD COUNT",
            font=(
                "Segoe UI",
                9,
                "bold"
            ),
            bg="#263548",
            fg="#9CA3AF"
        ).pack(
            pady=(10, 0)
        )


        self.count_value = tk.Label(
            count_card,
            text="0",
            font=(
                "Segoe UI",
                28,
                "bold"
            ),
            bg="#263548",
            fg="white"
        )

        self.count_value.pack(
            pady=(0, 10)
        )


        # ====================================================
        # CURRENT FRAME ZONE COUNTS
        # ====================================================

        self.free_value = self.create_analysis_label(
            analysis_panel,
            "FREE       : 0",
            "#22C55E"
        )

        self.moderate_value = self.create_analysis_label(
            analysis_panel,
            "MODERATE   : 0",
            "#FACC15"
        )

        self.congested_value = self.create_analysis_label(
            analysis_panel,
            "CONGESTED  : 0",
            "#EF4444"
        )

        self.na_value = self.create_analysis_label(
            analysis_panel,
            "N/A        : 0",
            "#9CA3AF"
        )


        # ====================================================
        # STATISTICS
        # ====================================================

        stats_frame = tk.Frame(
            analysis_panel,
            bg="#263548"
        )

        stats_frame.pack(
            fill="x",
            padx=15,
            pady=12
        )


        self.avg_value = tk.Label(
            stats_frame,
            text="Average Count: 0.00",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="white"
        )

        self.avg_value.pack(
            anchor="w",
            padx=12,
            pady=(10, 5)
        )


        self.max_value = tk.Label(
            stats_frame,
            text="Maximum Count: 0",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="white"
        )

        self.max_value.pack(
            anchor="w",
            padx=12,
            pady=5
        )


        self.min_value = tk.Label(
            stats_frame,
            text="Minimum Count: 0",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#263548",
            fg="white"
        )

        self.min_value.pack(
            anchor="w",
            padx=12,
            pady=(5, 10)
        )


        # ====================================================
        # ZONE LEGEND
        # ====================================================

        tk.Label(
            analysis_panel,
            text="ZONE STATUS",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            bg="#1F2937",
            fg="#9CA3AF"
        ).pack(
            pady=(8, 5)
        )


        legend = tk.Frame(
            analysis_panel,
            bg="#1F2937"
        )

        legend.pack(
            fill="x",
            padx=20
        )


        self.create_legend(
            legend,
            "FREE",
            "#22C55E"
        )

        self.create_legend(
            legend,
            "MODERATE",
            "#FACC15"
        )

        self.create_legend(
            legend,
            "CONGESTED",
            "#EF4444"
        )

        self.create_legend(
            legend,
            "N/A",
            "#9CA3AF"
        )


    # ========================================================
    # ANALYSIS LABEL
    # ========================================================

    def create_analysis_label(
        self,
        parent,
        text,
        color
    ):

        label = tk.Label(
            parent,
            text=text,
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            bg="#263548",
            fg=color,
            anchor="w",
            padx=15,
            pady=7
        )

        label.pack(
            fill="x",
            padx=15,
            pady=3
        )

        return label


    # ========================================================
    # LEGEND
    # ========================================================

    def create_legend(
        self,
        parent,
        text,
        color
    ):

        row = tk.Frame(
            parent,
            bg="#1F2937"
        )

        row.pack(
            fill="x",
            pady=2
        )


        dot = tk.Label(
            row,
            text="●",
            font=(
                "Segoe UI",
                11
            ),
            bg="#1F2937",
            fg=color
        )

        dot.pack(
            side="left"
        )


        label = tk.Label(
            row,
            text=text,
            font=(
                "Segoe UI",
                9
            ),
            bg="#1F2937",
            fg="#D1D5DB"
        )

        label.pack(
            side="left",
            padx=5
        )


    # ========================================================
    # LOAD SAVED CONFIGURATION
    # ========================================================

    def load_saved_configuration(self):

        camera_name = os.path.splitext(
            os.path.basename(
                self.video_path
            )
        )[0]

        config = load_camera_config(
            camera_name
        )

        if config is None:
            return


        values = [

            (
                self.row1_entry,
                config.get("row1_area")
            ),

            (
                self.row2_entry,
                config.get("row2_area")
            ),

            (
                self.row3_entry,
                config.get("row3_area")
            )
        ]


        for entry, value in values:

            if value is not None:

                entry.insert(
                    0,
                    str(value)
                )


    # ========================================================
    # GET AREA
    # ========================================================

    def parse_area(
        self,
        entry
    ):

        value = entry.get().strip()

        if value == "":
            return None

        try:

            number = float(value)

            if number <= 0:
                raise ValueError

            return number

        except Exception:

            raise ValueError(
                "Area values must be positive numbers "
                "or left blank for N/A."
            )


    # ========================================================
    # SAVE AND START
    # ========================================================

    def save_and_start(self):

        if self.processing:
            return


        try:

            row1 = self.parse_area(
                self.row1_entry
            )

            row2 = self.parse_area(
                self.row2_entry
            )

            row3 = self.parse_area(
                self.row3_entry
            )

        except ValueError as e:

            messagebox.showerror(
                "Invalid Area",
                str(e)
            )

            return


        camera_name = os.path.splitext(
            os.path.basename(
                self.video_path
            )
        )[0]


        save_camera_config(
            camera_name,
            row1,
            row2,
            row3
        )


        self.processing = True


        self.start_button.config(
            state="disabled"
        )


        self.status_value.config(
            text="Starting video processing..."
        )


        self.callback(
            row1,
            row2,
            row3,
            self
        )


    # ========================================================
    # UPDATE VIDEO
    # ========================================================

    def update_video(
        self,
        image
    ):

        if not isinstance(
            image,
            Image.Image
        ):

            image = Image.fromarray(
                image
            )


        # ----------------------------------------------------
        # Use the actual available video-panel size
        # ----------------------------------------------------

        available_width = (
            self.video_display.winfo_width()
        )

        available_height = (
            self.video_display.winfo_height()
        )


        if available_width <= 1:
            available_width = 1000

        if available_height <= 1:
            available_height = 650


        # Small margin so image does not touch edges

        max_width = max(
            100,
            available_width - 10
        )

        max_height = max(
            100,
            available_height - 10
        )


        scale = min(

            max_width / image.width,

            max_height / image.height,

            1
        )


        new_size = (

            max(
                1,
                int(
                    image.width * scale
                )
            ),

            max(
                1,
                int(
                    image.height * scale
                )
            )
        )


        image = image.resize(
            new_size,
            Image.Resampling.LANCZOS
        )


        photo = ImageTk.PhotoImage(
            image
        )


        self.video_display.config(
            image=photo,
            text=""
        )


        self.video_display.image = photo


    # ========================================================
    # UPDATE LIVE ANALYSIS
    # ========================================================

    def update_analysis(
        self,
        frame_number,
        count,
        free,
        moderate,
        congested,
        na,
        average,
        maximum,
        minimum
    ):

        # ====================================================
        # CURRENT FRAME COUNT
        # ====================================================

        self.count_value.config(
            text=str(count)
        )


        # ====================================================
        # CURRENT FRAME ZONE COUNTS
        #
        # IMPORTANT:
        # These are NOT cumulative.
        # They represent ONLY this frame.
        # ====================================================

        self.free_value.config(
            text=f"FREE       : {free}"
        )

        self.moderate_value.config(
            text=f"MODERATE   : {moderate}"
        )

        self.congested_value.config(
            text=f"CONGESTED  : {congested}"
        )

        self.na_value.config(
            text=f"N/A        : {na}"
        )


        # ====================================================
        # OVERALL VIDEO STATISTICS
        # ====================================================

        self.avg_value.config(
            text=f"Average Count: {average:.2f}"
        )

        self.max_value.config(
            text=f"Maximum Count: {maximum:.0f}"
        )

        self.min_value.config(
            text=f"Minimum Count: {minimum:.0f}"
        )


        # ====================================================
        # STATUS
        # ====================================================

        self.status_value.config(
            text=f"Processing frame {frame_number}"
        )


    # ========================================================
    # PROCESSING FINISHED
    # ========================================================

    def processing_finished(
        self,
        stats
    ):

        self.processing = False


        self.status_value.config(
            text="Processing completed"
        )


        # ====================================================
        # KEEP FINAL VIDEO STATISTICS
        # ====================================================

        self.avg_value.config(
            text=
            f"Average Count: "
            f"{stats['avg_count']:.2f}"
        )


        self.max_value.config(
            text=
            f"Maximum Count: "
            f"{stats['max_count']}"
        )


        self.min_value.config(
            text=
            f"Minimum Count: "
            f"{stats['min_count']}"
        )


        # ====================================================
        # IMPORTANT
        #
        # DO NOT CHANGE:
        # FREE
        # MODERATE
        # CONGESTED
        # N/A
        #
        # They should continue showing the LAST
        # PROCESSED FRAME'S values.
        # ====================================================


        self.start_button.config(
            state="normal"
        )


    # ========================================================
    # PROCESSING ERROR
    # ========================================================

    def processing_error(
        self,
        error
    ):

        self.processing = False


        self.start_button.config(
            state="normal"
        )


        self.status_value.config(
            text="Processing failed"
        )


        messagebox.showerror(
            "Processing Error",
            str(error)
        )


    # ========================================================
    # RUN
    # ========================================================

    def run(self):

        self.root.mainloop()


# ============================================================
# START DASHBOARD
# ============================================================

def start_dashboard(
    video_path,
    callback
):

    dashboard = AreaDashboard(
        video_path,
        callback
    )

    dashboard.run()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    import sys


    if len(sys.argv) < 2:

        print(
            "Usage: python area_dashboard.py <video>"
        )

        sys.exit(1)


    video_path = sys.argv[1]


    def test_callback(
        row1,
        row2,
        row3,
        dashboard
    ):

        print(
            "AREA_CONFIG:",
            row1,
            row2,
            row3
        )


    start_dashboard(
        video_path,
        test_callback
    )