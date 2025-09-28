#!/usr/bin/env python3
import http.server
import socketserver
import json
import urllib.parse
from datetime import datetime

class LogoMakerHandler(http.server.BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        # Handle CORS preflight requests
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()
    
    def do_GET(self):
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = {"status": "ok"}
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/generate':
            self.handle_generate()
        else:
            self.send_response(404)
            self.end_headers()
    
    def handle_generate(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        data = json.loads(post_data.decode('utf-8'))
        
        # Simple mock response with a better placeholder
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        
        # Create a more interesting mock logo based on the prompt
        prompt = data.get('prompt', 'logo').lower()
        if 'tech' in prompt or 'modern' in prompt:
            logo_text = "TECH"
            bg_color = "4F46E5"
            text_color = "FFFFFF"
        elif 'food' in prompt or 'restaurant' in prompt:
            logo_text = "FOOD"
            bg_color = "F59E0B"
            text_color = "FFFFFF"
        elif 'health' in prompt or 'medical' in prompt:
            logo_text = "HEALTH"
            bg_color = "10B981"
            text_color = "FFFFFF"
        elif 'creative' in prompt or 'design' in prompt:
            logo_text = "CREATIVE"
            bg_color = "EC4899"
            text_color = "FFFFFF"
        else:
            logo_text = "LOGO"
            bg_color = "6B7280"
            text_color = "FFFFFF"
        
        response = {
            "image_url": f"https://via.placeholder.com/512x512/{bg_color}/{text_color}?text={logo_text}",
            "id": 1
        }
        self.wfile.write(json.dumps(response).encode())

if __name__ == "__main__":
    PORT = 8000
    with socketserver.TCPServer(("", PORT), LogoMakerHandler) as httpd:
        print(f"Server running at http://localhost:{PORT}")
        print("Available endpoints:")
        print("  GET  /health - Health check")
        print("  POST /generate - Generate logo")
        httpd.serve_forever()
