import sys
import re

def nextVer(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return

    if len(lines) < 7:
        print("Error: The file has fewer than 7 lines.")
        return

    line_number = 6  # Zero-based index for the 7th line
    original_line = lines[line_number]

    # Extract version string enclosed in quotes using regex
    match = re.search(r'"([^"]+)"', original_line)
    if not match:
        print(f"Error: Could not find a version string on line {line_number + 1}.")
        return

    old_version_str = match.group(1)
    parts = old_version_str.split('.')

    try:
        # Increment the last part of the version
        new_version_parts = parts[:-1] + [str(int(parts[-1]) + 1)]
        print( new_version_parts)
    except ValueError:
        print(f"Error: Invalid version format on line {line_number + 1}: '{old_version_str}'")
        return

    new_version_str = '.'.join(new_version_parts)
    updated_line = re.sub(r'"([^"]+)"', f'"{new_version_str}"', original_line)
    print(updated_line)

    # Replace the old version string in the lines array with the updated one
    lines[line_number] = updated_line

    # Write the updated content back to the file
    try:
        with open(filename, 'w') as f:
            f.writelines(lines)
        print(f"Successfully updated version in '{filename}'.")
    except Exception as e:
        print(f"Error writing to file: {e}")

if __name__ == "__main__":
    nextVer(sys.argv[1])