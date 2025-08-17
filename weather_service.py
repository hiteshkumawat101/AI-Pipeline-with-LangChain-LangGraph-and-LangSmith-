"""Weather service for fetching real-time weather data."""

import requests
from typing import Dict, Any, Optional
from config import Config

class WeatherService:
    """Service for fetching weather data from OpenWeatherMap API."""
    
    def __init__(self):
        """Initialize the weather service."""
        self.api_key = Config.OPENWEATHER_API_KEY
        self.base_url = Config.OPENWEATHER_BASE_URL
        
        if not self.api_key:
            raise ValueError("OpenWeatherMap API key is required")
    
    def get_current_weather(self, city: str, country_code: str = "") -> Dict[str, Any]:
        """
        Get current weather for a specific city.
        
        Args:
            city: City name
            country_code: Country code (optional)
            
        Returns:
            Dictionary containing weather information
        """
        try:
            location = f"{city},{country_code}" if country_code else city
            url = f"{self.base_url}/weather"
            params = {
                "q": location,
                "appid": self.api_key,
                "units": "metric"  # Use metric units
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            return self._format_weather_data(data)
            
        except requests.RequestException as e:
            raise Exception(f"Failed to fetch weather data: {str(e)}")
        except Exception as e:
            raise Exception(f"Error processing weather data: {str(e)}")
    
    def _format_weather_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format raw weather data into a clean structure.
        
        Args:
            data: Raw weather data from API
            
        Returns:
            Formatted weather data
        """
        try:
            return {
                "city": data.get("name", "Unknown"),
                "country": data.get("sys", {}).get("country", "Unknown"),
                "temperature": data.get("main", {}).get("temp", 0),
                "feels_like": data.get("main", {}).get("feels_like", 0),
                "humidity": data.get("main", {}).get("humidity", 0),
                "pressure": data.get("main", {}).get("pressure", 0),
                "description": data.get("weather", [{}])[0].get("description", "Unknown"),
                "wind_speed": data.get("wind", {}).get("speed", 0),
                "wind_direction": data.get("wind", {}).get("deg", 0),
                "visibility": data.get("visibility", 0),
                "timestamp": data.get("dt", 0)
            }
        except Exception as e:
            raise Exception(f"Error formatting weather data: {str(e)}")
    
    def get_weather_summary(self, city: str, country_code: str = "") -> str:
        """
        Get a human-readable weather summary.
        
        Args:
            city: City name
            country_code: Country code (optional)
            
        Returns:
            Formatted weather summary string
        """
        weather_data = self.get_current_weather(city, country_code)
        
        summary = (
            f"Weather in {weather_data['city']}, {weather_data['country']}:\n"
            f"• Temperature: {weather_data['temperature']}°C (feels like {weather_data['feels_like']}°C)\n"
            f"• Conditions: {weather_data['description'].capitalize()}\n"
            f"• Humidity: {weather_data['humidity']}%\n"
            f"• Wind: {weather_data['wind_speed']} m/s\n"
            f"• Pressure: {weather_data['pressure']} hPa"
        )
        
        return summary
