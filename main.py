import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

class CICDToolApp:
    def __init__(self, master):
        self.master = master
        master.title("CI/CD Command Generator")

        # --- 1. Data Setup ---
        self.PROJECTS = [
            "1bcoder", "simargl", "svitovyd", "gamayun", "syryn", 
            "vyrii", "khors", "alkonost", "radogast", "yasna", 
            "boyan", "magura", "panteon"
        ]
        
        # State management for project selections
        self.project_states = {
            name: {"enabled": False, "build": False, "git": False, "message": ""}
            for name in self.PROJECTS
        }

        # --- 2. Main Layout Setup (Splitter using PanedWindow) ---
        
        # Configure the main window for resizing
        master.geometry("1200x700")

        # Create a PanedWindow to handle the split layout
        self.paned_window = ttk.PanedWindow(master, orient=tk.HORIZONTAL)
        self.paned_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # --- Left Panel: Project Cards Frame ---
        self.left_frame = ttk.Frame(self.paned_window, width=350)
        self.paned_window.add(self.left_frame, weight=1)
        self.setup_left_panel()

        # --- Right Panel: Command Output Frame ---
        self.right_frame = ttk.Frame(self.paned_window, width=800)
        self.paned_window.add(self.right_frame, weight=3)
        self.setup_right_panel()

        # --- UI Elements Setup ---
        self.setup_header_input()
        self.setup_generate_button()
        
        # Initialize the output text widget
        # wrap=tk.NONE ensures text stays on one line unless manually added newlines
        self.output_text = scrolledtext.ScrolledText(self.right_frame, wrap=tk.NONE, undo=True)
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.output_text.insert(tk.END, "Готово. Натисніть [ >>> ] для генерації команд.")


    def setup_left_panel(self):
        """Creates the left panel containing the path input and project list."""
        
        # 1. Base Path/Prefix Input
        input_frame = ttk.LabelFrame(self.left_frame, text="Базовий шлях/Префікс:")
        input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.prefix_entry = ttk.Entry(input_frame, width=40)
        self.prefix_entry.pack(fill=tk.X, padx=5, pady=5)
        self.prefix_entry.insert(0, "C:\\Project\\")

        # 2. Project Cards Container
        self.project_list_container = ttk.Frame(self.left_frame)
        self.project_list_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Iterate through projects and create a card for each
        for project_name in self.PROJECTS:
            row_frame = ttk.Frame(self.project_list_container, relief='groove', borderwidth=1, padding=5) # <-- ИСПРАВЛЕНО ЗДЕСЬ
            row_frame.pack(fill=tk.X, pady=3)
            
            # Project Label
            ttk.Label(row_frame, text=project_name, width=15, anchor="w").pack(side=tk.LEFT)
            
            # Checkbox for Enable/Disable Card
            check_var = tk.BooleanVar(value=False)
            self.project_states[project_name]["enabled"] = False
            
            check_box = ttk.Checkbutton(row_frame, 
                                        text="Увімкнути", 
                                        variable=check_var,
                                        command=lambda p=project_name: self.toggle_project_state(p, check_var))
            check_box.pack(side=tk.LEFT, padx=5)

            # Build Checkbox
            build_var = tk.BooleanVar(value=False)
            self.project_states[project_name]["build"] = False
            build_cb = ttk.Checkbutton(row_frame, 
                                        text="Build", 
                                        variable=build_var,
                                        command=lambda p=project_name: self.toggle_project_state(p, build_var))
            build_cb.pack(side=tk.LEFT, padx=5)

            # Git Checkbox
            git_var = tk.BooleanVar(value=False)
            self.project_states[project_name]["git"] = False
            git_cb = ttk.Checkbutton(row_frame, 
                                      text="Git", 
                                      variable=git_var,
                                      command=lambda p=project_name: self.toggle_project_state(p, git_var))
            git_cb.pack(side=tk.LEFT, padx=5)
            
            # Bind the project name to the state dictionary reference for logic access
            self.project_states[project_name]["checkbox_vars"] = {
                "enable": check_var, 
                "build": build_var, 
                "git": git_var
            }


    def setup_right_panel(self):
        """Sets up the right panel with the output text area and the generation button."""
        
        # Button to generate commands
        gen_btn = ttk.Button(self.right_frame, text=" >>> Generate Commands", command=self.generate_commands, style="Accent.TButton")
        gen_btn.pack(pady=10, fill=tk.X, padx=5)
        
        # Output Text Widget
        self.output_text.pack(fill=tk.BOTH, expand=True)

    def setup_header_input(self):
        """Placeholder for header input setup (kept simple based on original design)."""
        pass


    def toggle_project_state(self, project_name, var):
        """Updates the state for a specific project based on the checkbox."""
        if var.get():
            self.project_states[project_name][var.name] = True
        else:
            self.project_states[project_name][var.name] = False
        # Clear the commit message if git is unchecked for this project
        self.project_states[project_name]["message"] = ""


    def generate_commands(self):
        """Core logic: Generates the combined command string from all selections."""
        
        prefix_path = self.prefix_entry.get()
        all_commands = []
        
        # 1. Iterate through all projects to build the command string
        for project_name in self.PROJECTS:
            state = self.project_states[project_name]
            
            # Check if the main enable checkbox is selected
            if state["enabled"]:
                
                # Project directory change
                command = f"cd {prefix_path}{project_name}\n"
                all_commands.append(command)

                # Build command
                if state["build"]:
                    build_cmd = "call build.bat && python nextVer.py pyproject.toml"
                    all_commands.append(f"{build_cmd}\n")

                # Git commands
                if state["git"]:
                    msg = state["message"]
                    if msg:
                        # Git sequence
                        git_cmds = [
                            "git add .",
                            f"git commit -m \"{msg}\"",
                            "git push"
                        ]
                        all_commands.extend(git_cmds)
                        
        # 2. Finalization
        final_output = "\n".join(all_commands)
        
        if not final_output.strip():
            output = "Всі вимкнені. Не вибрано жодних проєктів."
        else:
            # Add the final pause command
            final_output += "\n\npause"

        # Update the output widget
        self.output_text.delete('1.0', tk.END)
        self.output_text.insert(tk.END, final_output)
        messagebox.showinfo("Success", "Команди згенертовано. Перегляньте праву панель.")


if __name__ == "__main__":
    root = tk.Tk()
    # Apply a modern theme if available (ttk theme might vary by OS)
    try:
        style = ttk.Style()
        # Use a standard modern theme if available
        style.theme_use('clam') 
    except tk.TclError:
        pass
        
    app = CICDToolApp(root)
    root.mainloop()