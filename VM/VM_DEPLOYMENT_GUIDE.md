# TensorSwitch VM Deployment Guide

**Date**: October 7, 2025
**VM**: tensorswitch.int.janelia.org (<vm-ip>)
**Live URL**: http://tensorswitch.int.janelia.org

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Files Created/Modified on VM](#files-createdmodified-on-vm)
3. [SELinux Configuration](#selinux-configuration-changes)
4. [Deployment Process](#deployment-process-step-by-step)
5. [How to Update Deployment](#how-to-update-deployment)
6. [Service Management](#service-management)
7. [Network Flow](#network-flow-diagram)
8. [Troubleshooting](#troubleshooting-commands)
9. [Security Considerations](#security-considerations)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    External Users (Browsers)                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ HTTP (Port 80)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  tensorswitch.int.janelia.org                    │
│                         (VM: <vm-ip>)                            │
│                                                                   │
│  ┌────────────────────────────────────────────────────────┐    │
│  │               nginx (Port 80)                          │    │
│  │         Reverse Proxy + Load Balancer                  │    │
│  │   Config: /etc/nginx/conf.d/tensorswitch.conf          │    │
│  └───────────────────┬────────────────────────────────────┘    │
│                      │                                           │
│                      │ Proxy Pass                                │
│                      ▼                                           │
│  ┌────────────────────────────────────────────────────────┐    │
│  │        TensorSwitch GUI (Port 5000)                    │    │
│  │         Panel/Bokeh Server                             │    │
│  │   Process: python3.12 launch_gui.py                    │    │
│  │   Managed by: systemd (tensorswitch-gui.service)       │    │
│  └───────────────────┬────────────────────────────────────┘    │
│                      │                                           │
│                      │ Reads from                                │
│                      ▼                                           │
│  ┌────────────────────────────────────────────────────────┐    │
│  │        /opt/tensorswitch/ (Git Repository)             │    │
│  │         Branch: develop                                │    │
│  │         Pixi Environment: .pixi/envs/default/          │    │
│  └────────────────────────────────────────────────────────┘    │
│                                                                   │
│  ┌────────────────────────────────────────────────────────┐    │
│  │    Shared Filesystem (NFS/GPFS)                        │    │
│  │    /groups/<lab>/home/<user>/                          │    │
│  │    - User data, configs, SSH keys                      │    │
│  └────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────┘
```

---

## Files Created/Modified on VM

### 1. Application Code
**Location**: `/opt/tensorswitch/`
```
/opt/tensorswitch/
├── .git/                          # Git repository
├── .pixi/                         # Pixi environment
│   └── envs/default/              # Python 3.13.3 + dependencies
│       └── bin/python3.12         # Python interpreter
├── src/tensorswitch/
│   ├── gui/                       # GUI application
│   │   ├── app.py                 # Main GUI code
│   │   ├── launch_gui.py          # Server launcher
│   │   ├── ai/                    # AI assistant
│   │   ├── format_detection/      # Smart mode
│   │   └── lab_paths_system/      # Lab paths
│   └── tasks/                     # Conversion tasks
├── pixi.lock                      # Locked dependencies
└── pyproject.toml                 # Project config
```

**Ownership**: `<service-user>:<group>`
**How created**: `git clone -b develop git@github.com:JaneliaSciComp/tensorswitch.git`

---

### 2. Systemd Service
**Location**: `/etc/systemd/system/tensorswitch-gui.service`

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
Environment="PATH=/misc/lsf/10.1/linux3.10-glibc2.17-x86_64/bin:/opt/tensorswitch/.pixi/envs/default/bin:/usr/local/bin:/usr/bin:/bin"

[Install]
WantedBy=multi-user.target
```

**Purpose**: Auto-start TensorSwitch GUI on boot, restart on failure
**SELinux Context**: `systemd_unit_file_t` (applied via `restorecon`)

**Important Notes**:
- ⚠️ **LSF Path Required**: The PATH must include `/misc/lsf/10.1/linux3.10-glibc2.17-x86_64/bin` for cluster job submission to work
- Without LSF path, GUI cluster submissions will fail with `FileNotFoundError: 'bsub'`
- This was fixed on October 23, 2025 after user bug report

**Service Commands**:
```bash
sudo systemctl status tensorswitch-gui    # Check status
sudo systemctl restart tensorswitch-gui   # Restart service
sudo journalctl -u tensorswitch-gui -f    # View logs
```

---

### 3. Nginx Configuration
**Location**: `/etc/nginx/conf.d/tensorswitch.conf`

```nginx
# TensorSwitch GUI reverse proxy configuration

upstream tensorswitch_backend {
    server localhost:5000;
}

server {
    listen 80;
    server_name tensorswitch.int.janelia.org;

    # Increase timeouts for long-running operations
    proxy_read_timeout 300;
    proxy_connect_timeout 300;
    proxy_send_timeout 300;

    # WebSocket support for Bokeh/Panel
    location / {
        proxy_pass http://tensorswitch_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket headers
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";

        # Disable buffering for real-time updates
        proxy_buffering off;
    }

    # Access and error logs
    access_log /var/log/nginx/tensorswitch_access.log;
    error_log /var/log/nginx/tensorswitch_error.log;
}
```

**Purpose**: Reverse proxy HTTP traffic from port 80 to port 5000
**SELinux Context**: `httpd_config_t` (applied via `restorecon`)

**Log Files**:
- Access: `/var/log/nginx/tensorswitch_access.log`
- Errors: `/var/log/nginx/tensorswitch_error.log`

---

### 4. Pixi Installation
**Location**: `/groups/<lab>/home/<user>/.pixi/`

```
~/.pixi/
└── bin/
    └── pixi                       # Pixi executable (v0.56.0)
```

**Added to PATH**: via `~/.bashrc`

---

## SELinux Configuration Changes

SELinux (Security-Enhanced Linux) was the main challenge. Three changes were required:

### 1. Systemd Service File Context
```bash
sudo restorecon -v /etc/systemd/system/tensorswitch-gui.service
# Changed from: user_tmp_t
# Changed to:   systemd_unit_file_t
```

### 2. Nginx Config File Context
```bash
sudo restorecon -v /etc/nginx/conf.d/tensorswitch.conf
# Changed from: user_tmp_t
# Changed to:   httpd_config_t
```

### 3. Network Connection Boolean
```bash
sudo setsebool -P httpd_can_network_connect 1
# Allows nginx to connect to backend services (port 5000)
```

**Why needed**: SELinux blocks nginx from making network connections by default

---

## Deployment Process (Step-by-Step)

### Phase 1: Environment Setup
```bash
# 1. SSH to VM
ssh <service-user>@tensorswitch.int.janelia.org

# 2. Install Pixi
curl -fsSL https://pixi.sh/install.sh | bash
source ~/.bashrc

# 3. Create /opt/tensorswitch directory
sudo mkdir -p /opt/tensorswitch
sudo chown <service-user>:<group> /opt/tensorswitch
```

### Phase 2: Application Deployment
```bash
# 4. Clone repository (develop branch - has GUI)
git clone -b develop git@github.com:JaneliaSciComp/tensorswitch.git /opt/tensorswitch

# 5. Install dependencies
cd /opt/tensorswitch
pixi install

# 6. Test GUI locally (optional verification)
pixi run python src/tensorswitch/gui/launch_gui.py
# Press Ctrl+C to stop after verifying it works
```

### Phase 3: Systemd Service Setup
```bash
# 7. Create service file
cat > /tmp/tensorswitch-gui.service << 'EOF'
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
Environment="PATH=/misc/lsf/10.1/linux3.10-glibc2.17-x86_64/bin:/opt/tensorswitch/.pixi/envs/default/bin:/usr/local/bin:/usr/bin:/bin"

[Install]
WantedBy=multi-user.target
EOF

# 8. Install and enable service
sudo mv /tmp/tensorswitch-gui.service /etc/systemd/system/
sudo restorecon -v /etc/systemd/system/tensorswitch-gui.service
sudo systemctl daemon-reload
sudo systemctl enable tensorswitch-gui.service
sudo systemctl start tensorswitch-gui.service

# 9. Verify service is running
sudo systemctl status tensorswitch-gui
```

### Phase 4: Nginx Configuration
```bash
# 10. Create nginx config
cat > /tmp/tensorswitch.conf << 'EOF'
upstream tensorswitch_backend {
    server localhost:5000;
}

server {
    listen 80;
    server_name tensorswitch.int.janelia.org;
    proxy_read_timeout 300;
    proxy_connect_timeout 300;
    proxy_send_timeout 300;

    location / {
        proxy_pass http://tensorswitch_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_buffering off;
    }

    access_log /var/log/nginx/tensorswitch_access.log;
    error_log /var/log/nginx/tensorswitch_error.log;
}
EOF

# 11. Install nginx config
sudo mv /tmp/tensorswitch.conf /etc/nginx/conf.d/
sudo restorecon -v /etc/nginx/conf.d/tensorswitch.conf
sudo systemctl enable nginx
```

### Phase 5: SELinux Fixes
```bash
# 12. Enable nginx network connections
sudo setsebool -P httpd_can_network_connect 1

# 13. Restart nginx
sudo systemctl restart nginx

# 14. Verify both services
sudo systemctl status tensorswitch-gui
sudo systemctl status nginx

# 15. Check ports are listening
sudo ss -tlnp | grep :80
sudo ss -tlnp | grep :5000
```

### Phase 6: Test External Access
Open browser and navigate to: **http://tensorswitch.int.janelia.org**

---

## How to Update Deployment

**IMPORTANT**: The VM does **NOT** auto-update when you push changes to the develop branch. You must manually update.

### Standard Update Process

```bash
# 1. SSH to VM
ssh <service-user>@tensorswitch.int.janelia.org

# 2. Navigate to repository
cd /opt/tensorswitch

# 3. Pull latest changes from develop branch
git pull origin develop

# 4. (Optional) Reinstall dependencies if pyproject.toml or pixi.lock changed
pixi install

# 5. Restart the GUI service to load new code
sudo systemctl restart tensorswitch-gui

# 6. Verify it's running
sudo systemctl status tensorswitch-gui

# 7. Check logs for any errors
sudo journalctl -u tensorswitch-gui -n 50
```

### Update with Dependency Changes

If you modified `pyproject.toml` or dependencies:

```bash
cd /opt/tensorswitch
git pull origin develop
pixi install                           # Reinstall dependencies
sudo systemctl restart tensorswitch-gui
```

### Quick Update (Code Only)

If you only changed Python code (no dependencies):

```bash
cd /opt/tensorswitch
git pull origin develop
sudo systemctl restart tensorswitch-gui
```

### Rollback to Previous Version

If the update breaks something:

```bash
cd /opt/tensorswitch
git log --oneline -5                   # See recent commits
git checkout <previous-commit-hash>    # Rollback to working version
sudo systemctl restart tensorswitch-gui
```

---

## Service Management

### Understanding the Service

The GUI runs as a **systemd background service**. You do **NOT** need to:
- Manually run `launch_gui.py`
- Keep a terminal session open
- Worry about it stopping when you disconnect

The service:
- ✅ Auto-starts on VM reboot
- ✅ Auto-restarts if it crashes
- ✅ Runs in background 24/7
- ✅ Managed by systemd (Linux service manager)

### Check if Service is Running

```bash
# Check service status
sudo systemctl status tensorswitch-gui

# Expected output:
# ● tensorswitch-gui.service - TensorSwitch GUI Server
#      Loaded: loaded (...)
#      Active: active (running) since ...
```

### View Service Logs

```bash
# View last 100 lines
sudo journalctl -u tensorswitch-gui -n 100

# Follow live logs (like tail -f)
sudo journalctl -u tensorswitch-gui -f

# View logs from last hour
sudo journalctl -u tensorswitch-gui --since "1 hour ago"

# View logs from specific date
sudo journalctl -u tensorswitch-gui --since "2025-10-07"
```

### Start/Stop/Restart Service

```bash
# Stop the GUI
sudo systemctl stop tensorswitch-gui

# Start the GUI
sudo systemctl start tensorswitch-gui

# Restart the GUI (use after code updates)
sudo systemctl restart tensorswitch-gui

# Reload systemd config (after editing service file)
sudo systemctl daemon-reload
```

### Enable/Disable Auto-Start

```bash
# Enable auto-start on boot (already enabled)
sudo systemctl enable tensorswitch-gui

# Disable auto-start on boot
sudo systemctl disable tensorswitch-gui

# Check if enabled
sudo systemctl is-enabled tensorswitch-gui
```

### Check Network Ports

```bash
# Check if port 5000 is listening (GUI)
sudo ss -tlnp | grep :5000

# Check if port 80 is listening (nginx)
sudo ss -tlnp | grep :80

# Expected output:
# LISTEN 0  128  0.0.0.0:5000  0.0.0.0:*  users:(("python3.12",pid=XXXX,fd=6))
# LISTEN 0  511  0.0.0.0:80    0.0.0.0:*  users:(("nginx",pid=XXXX,fd=11))
```

---

## Network Flow Diagram

```
User Browser
     │
     │ 1. HTTP Request
     │    GET http://tensorswitch.int.janelia.org/
     ▼
┌──────────────────┐
│  nginx (port 80) │
└────────┬─────────┘
         │ 2. Proxy Pass
         │    http://localhost:5000/
         ▼
┌────────────────────────┐
│  TensorSwitch GUI      │
│  (Panel/Bokeh server)  │
│  port 5000             │
└────────┬───────────────┘
         │ 3. WebSocket Upgrade
         │    (for real-time updates)
         ▼
┌────────────────────────┐
│  Bidirectional         │
│  WebSocket Connection  │
└────────────────────────┘
```

**Key Points**:
- Port 80: Public HTTP access
- Port 5000: Internal GUI server (localhost only)
- WebSocket: Required for Panel's interactive features
- SELinux: Required `httpd_can_network_connect` boolean

---

## Service Dependencies

```
System Boot
     │
     ▼
┌──────────────────┐
│  network.target  │
└────────┬─────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐  ┌──────────────────────┐
│ nginx  │  │ tensorswitch-gui     │
└────────┘  └──────────────────────┘
         │         │
         │         │
         ▼         ▼
         Both services running
         System ready
```

---

## Troubleshooting Commands

### Check Service Status
```bash
# TensorSwitch GUI
sudo systemctl status tensorswitch-gui
sudo journalctl -u tensorswitch-gui -n 100
sudo journalctl -u tensorswitch-gui -f  # Follow live

# Nginx
sudo systemctl status nginx
sudo nginx -t                           # Test config
tail -f /var/log/nginx/tensorswitch_error.log
```

### Check Network Ports
```bash
# See what's listening
sudo ss -tlnp | grep :80
sudo ss -tlnp | grep :5000

# Test local connectivity
curl http://localhost:5000
curl http://localhost:80
curl http://tensorswitch.int.janelia.org
```

### SELinux Debugging
```bash
# Check SELinux status
getenforce

# Check file contexts
ls -Z /etc/systemd/system/tensorswitch-gui.service
ls -Z /etc/nginx/conf.d/tensorswitch.conf

# Check SELinux booleans
getsebool httpd_can_network_connect

# View SELinux denials
sudo ausearch -m avc -ts recent
```

### Common Issues and Solutions

#### Issue: 502 Bad Gateway
```bash
# Solution: Enable SELinux boolean
sudo setsebool -P httpd_can_network_connect 1
sudo systemctl restart nginx
```

#### Issue: Service won't start
```bash
# Check logs for errors
sudo journalctl -u tensorswitch-gui -n 50

# Common causes:
# 1. Port 5000 already in use
sudo ss -tlnp | grep :5000

# 2. Python environment issues
/opt/tensorswitch/.pixi/envs/default/bin/python3.12 --version

# 3. Permission issues
ls -la /opt/tensorswitch/src/tensorswitch/gui/launch_gui.py
```

#### Issue: Changes not appearing
```bash
# Did you restart the service?
sudo systemctl restart tensorswitch-gui

# Check which code is running
cd /opt/tensorswitch
git status
git log -1
```

### Restart Services
```bash
# Restart TensorSwitch GUI
sudo systemctl restart tensorswitch-gui

# Restart nginx
sudo systemctl restart nginx

# Restart both
sudo systemctl restart tensorswitch-gui nginx
```

---

## Security Considerations

### Current Security Setup
- ✅ HTTP only (no HTTPS/SSL)
- ✅ No authentication (open access)
- ✅ SELinux enforcing mode
- ✅ Services run as non-root user (<service-user>)
- ❌ No firewall configured
- ❌ No rate limiting

### Recommended Future Improvements
1. **SSL/TLS**: Add HTTPS with Let's Encrypt certificates
2. **Authentication**: Integrate with Janelia Okta/SSO
3. **Rate Limiting**: Prevent abuse with nginx rate limits
4. **Monitoring**: Set up log monitoring and alerting
5. **Backups**: Automated backups of `/opt/tensorswitch`

---

## AI Assistant Configuration (✅ ENABLED - October 9, 2025)

### Current State
- AI Assistant is **FULLY CONFIGURED AND WORKING** ✅
- **Implementation**: EnvironmentFile with secure `.env` file storage (October 9, 2025)

### Multi-User Considerations
- Public deployment allows all users to share the same API quota
- AI usage costs are low (~$0.002-$0.005 per session with gpt-4o-mini)
- No user authentication currently implemented to track individual usage

### Options for Configuration
1. **EnvironmentFile with .env** (✅ **Recommended** - secure, easy to update, key not in git)
2. **Keep disabled** (if API costs are a concern)
3. **User-provided API keys** (requires GUI modification)
4. **Authentication layer** (for per-user usage tracking)

### How to Enable AI Assistant (Recommended Method)

**Full instructions**: See [`VM_API_KEY_SETUP.md`](VM_API_KEY_SETUP.md) for detailed step-by-step guide

**Quick Setup**:

```bash
# Step 1: Create secure .env file with API key
cd /opt/tensorswitch
echo "OPENAI_API_KEY=sk-proj-your-key-here" > .env
chmod 600 .env

# Step 2: Update service file to use EnvironmentFile
cat > /tmp/tensorswitch-gui.service << 'EOF'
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
Environment="PATH=/misc/lsf/10.1/linux3.10-glibc2.17-x86_64/bin:/opt/tensorswitch/.pixi/envs/default/bin:/usr/local/bin:/usr/bin:/bin"
EnvironmentFile=/opt/tensorswitch/.env

[Install]
WantedBy=multi-user.target
EOF

# Step 3: Install service file and apply SELinux context
sudo mv /tmp/tensorswitch-gui.service /etc/systemd/system/
sudo restorecon -v /etc/systemd/system/tensorswitch-gui.service

# Step 4: Reload systemd and restart service
sudo systemctl daemon-reload
sudo systemctl restart tensorswitch-gui

# Step 5: Verify API key is loaded
PID=$(pgrep -f "launch_gui.py")
sudo cat /proc/$PID/environ | tr '\0' '\n' | grep OPENAI_API_KEY
```

### Why EnvironmentFile is Better

**Security benefits**:
- ✅ API key stored in separate `.env` file (not in service file)
- ✅ `.env` file has 600 permissions (only owner can read/write)
- ✅ `.env` protected by `.gitignore` (never committed to git)
- ✅ Service file can safely be in version control
- ✅ Easy to update key without editing systemd files

**To update API key later**:
```bash
# Just edit the .env file and restart
nano /opt/tensorswitch/.env
sudo systemctl restart tensorswitch-gui
```

---

## Quick Reference

### Important Paths
| Purpose | Path |
|---------|------|
| Application Code | `/opt/tensorswitch/` |
| Systemd Service | `/etc/systemd/system/tensorswitch-gui.service` |
| Nginx Config | `/etc/nginx/conf.d/tensorswitch.conf` |
| Nginx Access Logs | `/var/log/nginx/tensorswitch_access.log` |
| Nginx Error Logs | `/var/log/nginx/tensorswitch_error.log` |
| Pixi Binary | `~/.pixi/bin/pixi` |
| Python Environment | `/opt/tensorswitch/.pixi/envs/default/` |

### Important Commands
| Task | Command |
|------|---------|
| View GUI logs | `sudo journalctl -u tensorswitch-gui -f` |
| Restart GUI | `sudo systemctl restart tensorswitch-gui` |
| Restart Nginx | `sudo systemctl restart nginx` |
| Test Nginx config | `sudo nginx -t` |
| Pull updates | `cd /opt/tensorswitch && git pull origin develop` |
| Check ports | `sudo ss -tlnp \| grep -E ':(80\|5000)'` |
| Check service status | `sudo systemctl status tensorswitch-gui` |

### Service URLs
| Service | URL |
|---------|-----|
| Public GUI | http://tensorswitch.int.janelia.org |
| Direct GUI (VM only) | http://localhost:5000 |

---

## Update Workflow Diagram

```
┌─────────────────────────────────────┐
│  1. Developer pushes to develop     │
│     branch on GitHub                │
└──────────────┬──────────────────────┘
               │
               │ (No auto-update!)
               ▼
┌─────────────────────────────────────┐
│  2. SSH to VM                       │
│     ssh <user>@tensorswitch...      │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  3. Pull changes                    │
│     cd /opt/tensorswitch            │
│     git pull origin develop         │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  4. (Optional) Update dependencies  │
│     pixi install                    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  5. Restart service                 │
│     sudo systemctl restart          │
│          tensorswitch-gui           │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  6. New code now live!              │
│     http://tensorswitch...          │
└─────────────────────────────────────┘
```

---

## Lessons Learned

### SELinux Challenges
1. **File contexts matter**: Files created in `/tmp` get `user_tmp_t` context
2. **Solution**: Always use `restorecon` after moving files to system directories
3. **Network connections**: nginx needs `httpd_can_network_connect` boolean enabled

### Systemd Best Practices
1. **Use absolute paths**: `/opt/tensorswitch/.pixi/envs/default/bin/python3.12` instead of `pixi run`
2. **Set environment**: Include `PATH` and any API keys in service file
3. **Auto-restart**: `Restart=always` ensures service recovers from crashes

### Nginx Configuration
1. **WebSocket support**: Required for Panel/Bokeh applications
2. **Timeouts**: Increased for long-running conversion jobs
3. **Buffering**: Disabled for real-time progress updates

---

## Summary

**What we deployed**:
- TensorSwitch GUI web application
- Auto-starting systemd service
- Nginx reverse proxy for public access
- Full development branch with **ALL features enabled** (including AI)

**What users can access**:
- http://tensorswitch.int.janelia.org
- All conversion tasks (TIFF/ND2/IMS → Zarr2/Zarr3/N5)
- Smart Mode format detection
- Cost estimation
- Lab paths integration
- Cluster job submission (LSF/Dask)
- ✅ **AI Assistant** (fully enabled and working)

**What's NOT enabled**:
- HTTPS/SSL
- User authentication

**How to maintain**:
- Pull changes: `git pull origin develop`
- Restart service: `sudo systemctl restart tensorswitch-gui`
- Monitor logs: `sudo journalctl -u tensorswitch-gui -f`

The deployment is **production-ready** for Janelia researchers to start testing!
