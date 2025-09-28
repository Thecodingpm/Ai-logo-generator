#!/usr/bin/env python3
"""
Cloud-based AI Logo Maker Server
"""
import http.server
import socketserver
import json
import urllib.parse
from datetime import datetime
import asyncio
import threading
import os
from cloud_ai_generator import CloudAILogoGenerator

class CloudLogoMakerHandler(http.server.BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        # Handle CORS preflight requests
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()
    
    def do_GET(self):
        if self.path == '/health':
            self.handle_health()
        elif self.path == '/model-info':
            self.handle_model_info()
        elif self.path.startswith('/outputs/'):
            self.handle_static_file()
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/generate':
            self.handle_generate()
        else:
            self.send_response(404)
            self.end_headers()
    
    def handle_health(self):
        """Health check endpoint"""
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        
        response = {
            "status": "ok",
            "timestamp": datetime.now().isoformat(),
            "ai_model": "Cloud AI Service",
            "service": cloud_generator.service
        }
        self.wfile.write(json.dumps(response).encode())
    
    def handle_model_info(self):
        """Get model information"""
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        
        model_info = cloud_generator.get_model_info()
        self.wfile.write(json.dumps(model_info).encode())
    
    def handle_static_file(self):
        """Serve static files from outputs directory"""
        try:
            # Extract filename from path
            filename = self.path.split('/')[-1]
            filepath = os.path.join("outputs", filename)
            
            # Check if file exists
            if not os.path.exists(filepath):
                self.send_response(404)
                self.end_headers()
                return
            
            # Determine content type
            if filename.lower().endswith('.png'):
                content_type = 'image/png'
            elif filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg'):
                content_type = 'image/jpeg'
            else:
                content_type = 'application/octet-stream'
            
            # Read and send file
            with open(filepath, 'rb') as f:
                file_data = f.read()
            
            self.send_response(200)
            self.send_header('Content-type', content_type)
            self.send_header('Content-Length', str(len(file_data)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Cache-Control', 'public, max-age=3600')
            self.end_headers()
            self.wfile.write(file_data)
            
        except Exception as e:
            print(f"Error serving static file: {e}")
            self.send_response(500)
            self.end_headers()
    
    def handle_generate(self):
        """Generate AI logo using cloud service"""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            prompt = data.get('prompt', '').strip()
            if not prompt:
                self.send_error_response(400, "Prompt is required")
                return
            
            # Run async generation in a new thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                # Generate logo using cloud service
                filename = loop.run_until_complete(cloud_generator.generate_logo(prompt))
                
                # Send success response
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                
                response = {
                    "success": True,
                    "image_url": f"http://localhost:8000/outputs/{filename}",
                    "filename": filename,
                    "prompt": prompt,
                    "generated_at": datetime.now().isoformat(),
                    "service": cloud_generator.service
                }
                self.wfile.write(json.dumps(response).encode())
                
            finally:
                loop.close()
                
        except Exception as e:
            print(f"Error generating logo: {e}")
            self.send_error_response(500, f"Failed to generate logo: {str(e)}")
    
    def send_error_response(self, status_code: int, message: str):
        """Send error response"""
        self.send_response(status_code)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        
        response = {
            "success": False,
            "error": message,
            "timestamp": datetime.now().isoformat()
        }
        self.wfile.write(json.dumps(response).encode())

if __name__ == "__main__":
    PORT = 8000
    
    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)
    
    # Initialize cloud generator (change service as needed)
    service = os.getenv("AI_SERVICE", "replicate")  # replicate, openai, huggingface
    cloud_generator = CloudAILogoGenerator(service)
    
    with socketserver.TCPServer(("", PORT), CloudLogoMakerHandler) as httpd:
        print(f"🌐 Cloud AI Logo Maker Server running at http://localhost:{PORT}")
        print(f"🤖 Using service: {service.upper()}")
        print("Available endpoints:")
        print("  GET  /health - Health check")
        print("  GET  /model-info - Model information")
        print("  POST /generate - Generate AI logo")
        print(f"\n🚀 Ready to generate logos with {service.upper()}!")
        print("💡 Set AI_SERVICE environment variable to change service")
        print("   Options: replicate, openai, huggingface")
        
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n👋 Shutting down Cloud AI Logo Maker Server...")
            httpd.shutdown()
