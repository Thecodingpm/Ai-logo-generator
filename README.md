# AI Logo Maker

A full-stack web application that generates professional logos using AI. Built with FastAPI, Next.js, and Stable Diffusion.

## Features

- **AI-Powered Logo Generation**: Uses Hugging Face Stable Diffusion to create unique logos
- **User Authentication**: Secure email/password registration and login with JWT tokens
- **Logo History**: View and manage all your previously generated logos
- **Modern UI**: Clean, responsive interface built with Next.js and TailwindCSS
- **Docker Ready**: Complete containerization with Docker Compose

## Tech Stack

### Backend
- **FastAPI**: Modern Python web framework
- **PostgreSQL**: Reliable database for user data and logo storage
- **Hugging Face Diffusers**: AI model integration for logo generation
- **JWT Authentication**: Secure token-based authentication
- **SQLAlchemy**: Database ORM

### Frontend
- **Next.js 14**: React framework with App Router
- **TypeScript**: Type-safe development
- **TailwindCSS**: Utility-first CSS framework
- **Custom Hooks**: Reusable authentication logic

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd logo-maker
   ```

2. **Start the application**
   ```bash
   docker-compose up --build
   ```

3. **Access the application**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Documentation: http://localhost:8000/docs

### First Time Setup

1. **Create an account**: Visit http://localhost:3000 and sign up
2. **Generate your first logo**: Use the dashboard to describe and generate logos
3. **View your history**: All generated logos are saved and accessible

## API Endpoints

### Authentication
- `POST /auth/signup` - Register new user
- `POST /auth/login` - Login user
- `GET /auth/me` - Get current user info

### Logo Generation
- `POST /generate` - Generate new logo (requires authentication)
- `GET /logos` - Get user's logo history (requires authentication)

### Health Check
- `GET /health` - API health status

## Development

### Backend Development

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

### Frontend Development

```bash
cd frontend
npm install
npm run dev
```

### Database Setup

The PostgreSQL database will be automatically created and tables will be initialized when you run the backend for the first time.

## Configuration

### Environment Variables

#### Backend
- `DATABASE_URL`: PostgreSQL connection string
- `SECRET_KEY`: JWT secret key (change in production)

#### Frontend
- `NEXT_PUBLIC_API_URL`: Backend API URL

## Project Structure

```
logo-maker/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── auth.py              # Authentication logic
│   ├── models.py            # Database models
│   ├── logo_generator.py    # AI logo generation
│   ├── requirements.txt     # Python dependencies
│   └── Dockerfile          # Backend container
├── frontend/
│   ├── src/
│   │   ├── app/            # Next.js pages
│   │   └── hooks/          # Custom React hooks
│   ├── package.json        # Node.js dependencies
│   └── Dockerfile         # Frontend container
├── outputs/                # Generated logo files
├── docker-compose.yml      # Multi-container setup
└── README.md              # This file
```

## Database Schema

### Users Table
- `id`: Primary key
- `email`: Unique email address
- `password_hash`: Bcrypt hashed password
- `created_at`: Account creation timestamp

### Logos Table
- `id`: Primary key
- `user_id`: Foreign key to users table
- `prompt`: User's logo description
- `image_url`: URL to generated logo file
- `created_at`: Generation timestamp

## Production Deployment

1. **Update environment variables** with production values
2. **Use a production database** (not the Docker PostgreSQL)
3. **Set up proper file storage** for generated logos
4. **Configure reverse proxy** (nginx) for production
5. **Enable HTTPS** for security

## Troubleshooting

### Common Issues

1. **Logo generation fails**: Check if the AI model is properly loaded
2. **Database connection errors**: Ensure PostgreSQL is running and accessible
3. **CORS errors**: Verify frontend and backend URLs are correctly configured

### Logs

View application logs:
```bash
docker-compose logs -f [service-name]
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For issues and questions, please create an issue in the repository.
