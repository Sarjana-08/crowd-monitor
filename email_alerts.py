#!/usr/bin/env python3
"""
SMTP Email Alert System for Crowd Monitoring
Sends alerts when threshold is exceeded
"""

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import sqlite3
from pathlib import Path
from datetime import datetime
import threading
import time
import json

class EmailAlertManager:
    """Manage email alerts and recipient database"""
    
    def __init__(self, db_path='alerts.db'):
        self.db_path = db_path
        self.init_database()
        self.alert_cooldown = 300  # Don't send alerts more than once per 5 minutes per recipient
        self.last_alert_time = {}
        self.smtp_config = self._load_smtp_config()
    
    def init_database(self):
        """Initialize SQLite database for email recipients"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables if not exist
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recipients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT,
                alert_enabled BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient_email TEXT NOT NULL,
                crowd_count REAL,
                threshold REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'sent'
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def _load_smtp_config(self):
        """Load SMTP configuration from JSON file"""
        config_path = Path('smtp_config.json')
        
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading SMTP config: {e}")
        
        # Return default config (needs to be configured)
        return {
            'smtp_server': 'smtp.gmail.com',
            'smtp_port': 587,
            'sender_email': 'your_email@gmail.com',
            'sender_password': 'your_app_password',
            'use_tls': True
        }
    
    def add_recipient(self, email, name=''):
        """Add email recipient to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(
                'INSERT OR IGNORE INTO recipients (email, name, alert_enabled) VALUES (?, ?, 1)',
                (email, name or email.split('@')[0])
            )
            
            conn.commit()
            conn.close()
            
            print(f"✓ Recipient added: {email}")
            return True
        except Exception as e:
            print(f"✗ Error adding recipient: {e}")
            return False
    
    def remove_recipient(self, email):
        """Remove email recipient"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM recipients WHERE email = ?', (email,))
            conn.commit()
            conn.close()
            
            print(f"✓ Recipient removed: {email}")
            return True
        except Exception as e:
            print(f"✗ Error removing recipient: {e}")
            return False
    
    def get_recipients(self, enabled_only=True):
        """Get list of recipients"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if enabled_only:
                cursor.execute('SELECT email, name FROM recipients WHERE alert_enabled = 1')
            else:
                cursor.execute('SELECT email, name FROM recipients')
            
            recipients = cursor.fetchall()
            conn.close()
            
            return recipients
        except Exception as e:
            print(f"✗ Error fetching recipients: {e}")
            return []
    
    def toggle_recipient(self, email, enabled):
        """Enable/disable alerts for a recipient"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('UPDATE recipients SET alert_enabled = ? WHERE email = ?', (enabled, email))
            conn.commit()
            conn.close()
            
            status = "enabled" if enabled else "disabled"
            print(f"✓ Recipient {email} alerts {status}")
            return True
        except Exception as e:
            print(f"✗ Error toggling recipient: {e}")
            return False
    
    def send_alert_email(self, recipient_email, crowd_count, threshold, frame_image=None):
        """
        Send alert email to recipient
        
        Args:
            recipient_email: Email address
            crowd_count: Current crowd count
            threshold: Alert threshold
            frame_image: Optional frame image path
        """
        # Check cooldown
        if recipient_email in self.last_alert_time:
            if time.time() - self.last_alert_time[recipient_email] < self.alert_cooldown:
                return False
        
        # Get recipient name
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT name FROM recipients WHERE email = ?', (recipient_email,))
        result = cursor.fetchone()
        recipient_name = result[0] if result else recipient_email.split('@')[0]
        conn.close()
        
        try:
            # Create message
            message = MIMEMultipart("alternative")
            message["Subject"] = f"🚨 CROWD ALERT - Count: {crowd_count:.0f}"
            message["From"] = self.smtp_config['sender_email']
            message["To"] = recipient_email
            
            # HTML content
            html_content = f"""
            <html>
            <body style="font-family: Arial, sans-serif; background-color: #f5f5f5;">
                <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1);">
                    
                    <h1 style="color: #d32f2f; text-align: center;">🚨 CROWD DENSITY ALERT</h1>
                    
                    <hr style="border: none; border-top: 2px solid #d32f2f;">
                    
                    <p>Dear <strong>{recipient_name}</strong>,</p>
                    
                    <p style="font-size: 16px; color: #333;">
                        A high crowd density has been detected in the monitoring area.
                    </p>
                    
                    <div style="background-color: #fff3cd; border-left: 4px solid #d32f2f; padding: 15px; margin: 20px 0; border-radius: 5px;">
                        <p style="margin: 0; font-size: 14px; color: #333;">
                            <strong>Current Crowd Count:</strong> <span style="color: #d32f2f; font-size: 20px; font-weight: bold;">{crowd_count:.0f}</span> people<br>
                            <strong>Alert Threshold:</strong> {threshold:.0f} people<br>
                            <strong>Excess:</strong> <span style="color: #d32f2f; font-weight: bold;">{max(0, crowd_count - threshold):.0f}</span> people above threshold<br>
                            <strong>Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                        </p>
                    </div>
                    
                    <h3 style="color: #333;">Recommended Actions:</h3>
                    <ul style="color: #555; line-height: 1.8;">
                        <li>Monitor the crowd density closely</li>
                        <li>Implement crowd control measures if necessary</li>
                        <li>Ensure emergency exits are clear</li>
                        <li>Alert security personnel if available</li>
                    </ul>
                    
                    <hr style="border: none; border-top: 1px solid #ddd; margin: 20px 0;">
                    
                    <p style="color: #999; font-size: 12px; text-align: center;">
                        This is an automated alert from the Real-Time Crowd Monitoring System<br>
                        Please do not reply to this email
                    </p>
                </div>
            </body>
            </html>
            """
            
            message.attach(MIMEText(html_content, "html"))
            
            # Attach image if provided
            if frame_image and Path(frame_image).exists():
                try:
                    with open(frame_image, 'rb') as attachment:
                        part = MIMEBase("application", "octet-stream")
                        part.set_payload(attachment.read())
                    
                    encoders.encode_base64(part)
                    part.add_header("Content-Disposition", f"attachment; filename= {Path(frame_image).name}")
                    message.attach(part)
                except Exception as e:
                    print(f"Could not attach image: {e}")
            
            # Send email
            with smtplib.SMTP(self.smtp_config['smtp_server'], self.smtp_config['smtp_port']) as server:
                if self.smtp_config.get('use_tls', True):
                    server.starttls()
                
                server.login(self.smtp_config['sender_email'], self.smtp_config['sender_password'])
                server.sendmail(
                    self.smtp_config['sender_email'],
                    recipient_email,
                    message.as_string()
                )
            
            # Record in history
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO alert_history (recipient_email, crowd_count, threshold, status) VALUES (?, ?, ?, ?)',
                (recipient_email, crowd_count, threshold, 'sent')
            )
            conn.commit()
            conn.close()
            
            self.last_alert_time[recipient_email] = time.time()
            
            print(f"✓ Alert sent to {recipient_email} (Count: {crowd_count:.0f})")
            return True
        
        except Exception as e:
            print(f"✗ Error sending email to {recipient_email}: {e}")
            
            # Record failure
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO alert_history (recipient_email, crowd_count, threshold, status) VALUES (?, ?, ?, ?)',
                (recipient_email, crowd_count, threshold, f'failed: {str(e)}')
            )
            conn.commit()
            conn.close()
            
            return False
    
    def send_alerts_batch(self, crowd_count, threshold):
        """Send alerts to all enabled recipients (threaded)"""
        recipients = self.get_recipients(enabled_only=True)
        
        if not recipients:
            return
        
        for email, name in recipients:
            # Use threading to avoid blocking
            thread = threading.Thread(
                target=self.send_alert_email,
                args=(email, crowd_count, threshold),
                daemon=True
            )
            thread.start()
    
    def get_alert_history(self, limit=50):
        """Get recent alert history"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT recipient_email, crowd_count, threshold, timestamp, status
                FROM alert_history
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (limit,))
            
            history = cursor.fetchall()
            conn.close()
            
            return history
        except Exception as e:
            print(f"✗ Error fetching history: {e}")
            return []
    
    def clear_alert_history(self):
        """Clear alert history"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM alert_history')
            conn.commit()
            conn.close()
            
            print("✓ Alert history cleared")
            return True
        except Exception as e:
            print(f"✗ Error clearing history: {e}")
            return False


def create_smtp_config_template():
    """Create template SMTP config file"""
    template = {
        "smtp_server": "smtp.gmail.com",
        "smtp_port": 587,
        "sender_email": "your_email@gmail.com",
        "sender_password": "your_app_password",
        "use_tls": True,
        "_notes": {
            "gmail": "Use App Password (https://myaccount.google.com/apppasswords)",
            "outlook": "Use normal password",
            "other_smtp": "Configure your SMTP provider details"
        }
    }
    
    config_path = Path('smtp_config.json')
    with open(config_path, 'w') as f:
        json.dump(template, f, indent=2)
    
    print(f"✓ SMTP config template created: {config_path}")
    print("  Please configure your SMTP settings before using email alerts")


if __name__ == "__main__":
    # Initialize system
    alert_manager = EmailAlertManager()
    
    print("\n" + "="*60)
    print("EMAIL ALERT SYSTEM INITIALIZATION")
    print("="*60 + "\n")
    
    # Create SMTP config template if not exists
    if not Path('smtp_config.json').exists():
        create_smtp_config_template()
    
    # Add sample recipients
    print("\n[Adding Sample Recipients]")
    alert_manager.add_recipient('admin@example.com', 'Admin')
    alert_manager.add_recipient('security@example.com', 'Security Team')
    
    # List recipients
    print("\n[Current Recipients]")
    for email, name in alert_manager.get_recipients():
        print(f"  • {name} ({email})")
    
    print("\n✓ Email alert system ready!")
    print("  Configure SMTP in: smtp_config.json")
