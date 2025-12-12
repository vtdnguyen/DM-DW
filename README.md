# DM-DW (Data Mining & Data Warehouse)

Welcome to the **DM-DW** project. This repository contains the source code and infrastructure configuration for a Data Mining and Data Warehouse solution. It is designed to be easily deployed using Docker and integrates with Supabase for backend and database services.

## 🚀 Project Overview

This project aims to provide a robust pipeline for data processing, storage, and analysis. It leverages containerization to ensure consistency across different environments.

**Key Features:**
* **Data Warehouse:** Centralized storage for structured data.
* **Supabase Integration:** Utilizes Supabase for scalable PostgreSQL database hosting, authentication, and API services.
* **Dockerized Deployment:** Fully containerized setup using Docker Compose for easy orchestration.

## 🛠 Prerequisites

Before you begin, ensure you have the following installed on your machine:

* [Docker](https://docs.docker.com/get-docker/)
* [Docker Compose](https://docs.docker.com/compose/install/)
* A [Supabase](https://supabase.com/) project (to obtain your API keys and database credentials).

## 📥 Installation & Setup

Follow these steps to get the project running locally.

### 1. Clone the Repository

```bash
git clone [https://github.com/vtdnguyen/DM-DW.git](https://github.com/vtdnguyen/DM-DW.git)
cd DM-DW
```

### 2. Configure Environment Variables
You must create a .env file to configure the connection to Supabase.

Create a file named .env in the root directory of the project.

Add the following Supabase credentials to the file. Replace the placeholder values with your actual project keys found in your Supabase Dashboard (under Project Settings > API).

### 3. Run the Application
Start the services using Docker Compose. This will build the images and start the containers in the background.
```bash
docker-compose up -d --build
```
### 4. Verify Status
Check if all containers are running correctly:
```bash
docker-compose ps
```
To stop the application:
```bash
docker-compose down
```
