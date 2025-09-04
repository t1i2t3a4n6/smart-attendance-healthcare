import os

# Get the current working directory
current_directory = os.getcwd()

# Create a new file named 'test.txt' in that directory
with open(os.path.join(current_directory, 'test.txt'), 'w') as f:
    f.write('This file was created by the script.')

print(f"The 'test.txt' file has been created at: {current_directory}")