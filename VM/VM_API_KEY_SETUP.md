# VM API Key Setup Guide

**Status**: ✅ **COMPLETED** on October 9, 2025 - AI Assistant is fully functional

This guide documents how the OpenAI API key was securely configured for the TensorSwitch GUI running on the VM. It also serves as a reference for updating or reconfiguring the API key in the future.

## Overview

The TensorSwitch GUI uses an OpenAI API key to power the AI assistant feature. For security, we store the API key in a separate environment file that is:
- Not committed to git (protected by .gitignore)
- Only readable by the service user (<service-user>)
- Loaded automatically by systemd

## Setup Instructions

### Step 1: SSH to the VM

```bash
ssh <service-user>@tensorswitch.int.janelia.org
```

### Step 2: Create the Environment File

```bash
# Navigate to the tensorswitch directory
cd /opt/tensorswitch

# Create the .env file with restricted permissions
touch .env
chmod 600 .env
```

The `chmod 600` command ensures only the owner (<service-user>) can read and write the file.

### Step 3: Add the API Key

Edit the `.env` file and add your OpenAI API key:

```bash
# Option A: Use nano editor
nano .env

# Option B: Use echo (replace YOUR_API_KEY with actual key)
echo "OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxx" > .env
```

The file should contain exactly one line:
```
OPENAI_API_KEY=your-actual-api-key-here
```

### Step 4: Update the systemd Service File

Edit the service file to use the EnvironmentFile:

```bash
sudo nano /etc/systemd/system/tensorswitch-gui.service
```

Add the `EnvironmentFile` line to the `[Service]` section:

```ini
[Unit]
Description=TensorSwitch GUI Server
After=network.target

[Service]
Type=simple
User=<service-user>
WorkingDirectory=/opt/tensorswitch
ExecStart=/opt/tensorswitch/.pixi/envs/default/bin/python3.12 src/tensorswitch/gui/launch_gui.py
Restart=always
RestartSec=10
Environment="PATH=/opt/tensorswitch/.pixi/envs/default/bin:/usr/local/bin:/usr/bin:/bin"
EnvironmentFile=/opt/tensorswitch/.env

[Install]
WantedBy=multi-user.target
```

### Step 5: Reload and Restart the Service

```bash
# Reload systemd configuration
sudo systemctl daemon-reload

# Restart the GUI service
sudo systemctl restart tensorswitch-gui

# Check service status
sudo systemctl status tensorswitch-gui
```

### Step 6: Verify the API Key is Loaded

```bash
# Get the process ID of the GUI
PID=$(pgrep -f "launch_gui.py")

# Check if OPENAI_API_KEY is in the environment
sudo cat /proc/$PID/environ | tr '\0' '\n' | grep OPENAI_API_KEY
```

You should see output like: `OPENAI_API_KEY=sk-proj-...` (showing your key is loaded)

## Testing the AI Assistant

1. Open your browser and navigate to: http://tensorswitch.int.janelia.org
2. The AI assistant panel should now be functional
3. Try asking a question like "How do I convert an ND2 file to Zarr?"

## Security Checklist

- ✅ `.env` file has `600` permissions (only owner can read/write)
- ✅ `.env` file is owned by `<service-user>` (the service user)
- ✅ `.env` is listed in `.gitignore` (won't be committed to git)
- ✅ Service file uses `EnvironmentFile=/opt/tensorswitch/.env`
- ✅ API key is not hardcoded in any Python files or service files in git

## Updating the API Key

If you need to change the API key later:

```bash
# 1. Edit the .env file
nano /opt/tensorswitch/.env

# 2. Restart the service
sudo systemctl restart tensorswitch-gui
```

## Troubleshooting

### AI assistant not working after setup

1. Check if the service is running:
   ```bash
   sudo systemctl status tensorswitch-gui
   ```

2. Check the service logs:
   ```bash
   sudo journalctl -u tensorswitch-gui -n 50
   ```

3. Verify the API key format (should start with `sk-proj-` or `sk-`):
   ```bash
   cat /opt/tensorswitch/.env
   ```

### Permission denied errors

Ensure the `.env` file is owned by the service user:
```bash
sudo chown <service-user>:<service-user> /opt/tensorswitch/.env
sudo chmod 600 /opt/tensorswitch/.env
```

### API key not being read

Check that the EnvironmentFile line is present in the service file:
```bash
grep EnvironmentFile /etc/systemd/system/tensorswitch-gui.service
```

If missing, add it and reload:
```bash
sudo systemctl daemon-reload
sudo systemctl restart tensorswitch-gui
```

## Important Notes

- **Never commit the `.env` file to git** - it's protected by `.gitignore`
- **Keep the API key secure** - only share with authorized personnel
- **Monitor usage** - OpenAI API usage is billed based on consumption
- **Cost consideration** - The AI assistant uses gpt-4o-mini (low cost ~$0.002-$0.005 per session)

## Multi-User Considerations

Since this VM is accessible to multiple users via the web interface:
- All users will share the same API key and quota
- Consider setting up usage monitoring or rate limiting if needed
- For production with many users, consider:
  - Implementing per-user API key input (requires GUI modification)
  - Adding authentication layer (Okta) to track individual usage
  - Using a shared lab/institutional API key with appropriate limits
