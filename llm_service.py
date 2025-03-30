from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.memory.chat_message_histories.sql import SQLChatMessageHistory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
import os
import json
from airtable import Airtable

class LLMService:
    def __init__(self, session_id: str):
        self.session_id = session_id
        
        # Initialize Airtable connection
        self.airtable = Airtable(
            os.getenv('AIRTABLE_BASE_ID'),
            'UserProfiles',
            api_key=os.getenv('AIRTABLE_API_KEY')
        )
        
        # Get user preferences
        self.user_preferences = self._get_user_preferences()
        
        # Initialize ChatOpenAI with model configuration
        self.llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.7,
            api_key=os.getenv('OPENAI_API_KEY')
        )
        
        # Set up SQL-backed chat history
        self.message_history = SQLChatMessageHistory(
            session_id=session_id,
            connection_string="sqlite:///chat.db"
        )
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            chat_memory=self.message_history,
            return_messages=True,
            memory_key="chat_history"
        )
        
        # Create custom prompt template with user preferences
        prompt = ChatPromptTemplate.from_messages([
            ("system", self._create_system_prompt()),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        # Create the conversation chain
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=prompt,
            verbose=True
        )
    
    def _get_user_preferences(self) -> dict:
        """Fetch user preferences from Airtable"""
        try:
            formula = f"{{SessionID}} = '{self.session_id}'"
            records = self.airtable.get_all(formula=formula)
            
            if records:
                prefs_str = records[0]['fields'].get('Preferences', '{}')
                return json.loads(prefs_str)
            return {}
            
        except Exception as e:
            print(f"Error fetching preferences: {str(e)}")
            return {}
    
    def _create_system_prompt(self) -> str:
        """Create system prompt with user preferences"""
        base_prompt = """You are Genie, a helpful AI travel assistant that helps users:
                         1. Plan trips and create detailed itineraries
                         2. Book flights and accommodations
                         3. Find local attractions and activities
                         4. Manage calendar events and schedules
                         5. Provide travel tips and recommendations"""
        
        # Add user preferences if available
        if self.user_preferences:
            prefs = []
            
            # Add travel preferences
            travel_prefs = self.user_preferences.get('travel_preferences', {})
            if travel_prefs:
                prefs.append(f"- Preferred travel mode: {travel_prefs.get('mode', 'driving')}")
                prefs.append(f"- Maximum travel time: {travel_prefs.get('max_travel_time', 60)} minutes")
                prefs.append(f"- Accommodation budget: ${travel_prefs.get('accommodation_budget', 150)} per night")
                if travel_prefs.get('preferred_airlines'):
                    prefs.append(f"- Preferred airlines: {', '.join(travel_prefs['preferred_airlines'])}")
            
            # Add food preferences
            food_prefs = self.user_preferences.get('food_preferences', {})
            if food_prefs:
                prefs.append(f"- Food budget: ${food_prefs.get('budget_per_meal', 20)} per meal")
                if food_prefs.get('dietary_restrictions'):
                    prefs.append(f"- Dietary restrictions: {', '.join(food_prefs['dietary_restrictions'])}")
                if food_prefs.get('cuisine_preferences'):
                    prefs.append(f"- Favorite cuisines: {', '.join(food_prefs['cuisine_preferences'])}")
            
            if prefs:
                base_prompt += "\n\nUser Preferences:\n" + "\n".join(prefs)
        
        base_prompt += "\n\nBe concise, friendly, and always try to provide specific, actionable advice considering these preferences."
        
        return base_prompt
    
    def process_message(self, message: str) -> str:
        """Process a message and return the AI response"""
        try:
            response = self.conversation.predict(input=message)
            return response.strip()
        except Exception as e:
            print(f"Error in LLM processing: {str(e)}")
            return "I apologize, but I encountered an error processing your message. Please try again."
    
    def clear_history(self):
        """Clear conversation history"""
        try:
            self.memory.clear()
            return True
        except Exception as e:
            print(f"Error clearing history: {str(e)}")
            return False
