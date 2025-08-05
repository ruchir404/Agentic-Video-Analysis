#!/usr/bin/env python3
"""
Agentic Video Understanding Chat Assistant
A comprehensive system for processing video streams, recognizing events,
and engaging in multi-turn conversations about video content.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import json
import asyncio
from abc import ABC, abstractmethod
import logging
from collections import deque
import threading
import queue

# Third-party imports (install via pip)
try:
    import torch
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from ultralytics import YOLO
    import requests
    import json
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    print(f"Missing dependencies: {e}")
    print("Install with: pip install torch transformers ultralytics sentence-transformers requests")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class VideoEvent:
    """Represents a detected event in the video"""
    timestamp: float
    event_type: str
    description: str
    confidence: float
    bounding_box: Optional[Tuple[int, int, int, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ConversationContext:
    """Maintains conversation state and context"""
    video_events: List[VideoEvent] = field(default_factory=list)
    video_summary: str = ""
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    current_video_path: Optional[str] = None
    analysis_complete: bool = False

class VideoProcessor:
    """Handles video processing and event detection"""
    
    def __init__(self):
        # Initialize YOLO model for object detection
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # nano version for speed
        except:
            logger.warning("YOLO model not available. Using mock detection.")
            self.yolo_model = None
        
        # Traffic light colors for detection
        self.traffic_light_colors = {
            'red': ([0, 0, 100], [10, 255, 255]),
            'yellow': ([20, 100, 100], [30, 255, 255]),
            'green': ([50, 100, 100], [70, 255, 255])
        }
        
    def extract_frames(self, video_path: str, frame_interval: int = 30) -> List[Tuple[float, np.ndarray]]:
        """Extract frames from video at specified intervals"""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps
                frames.append((timestamp, frame))
            
            frame_count += 1
        
        cap.release()
        return frames
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """Detect objects in a frame using YOLO"""
        if self.yolo_model is None:
            # Mock detection for demo purposes
            return [
                {'class': 'car', 'confidence': 0.85, 'bbox': [100, 200, 300, 400]},
                {'class': 'person', 'confidence': 0.92, 'bbox': [400, 100, 500, 350]}
            ]
        
        results = self.yolo_model(frame)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls)
                    confidence = float(box.conf)
                    bbox = box.xyxy[0].cpu().numpy().astype(int)
                    
                    detections.append({
                        'class': self.yolo_model.names[cls_id],
                        'confidence': confidence,
                        'bbox': bbox.tolist()
                    })
        
        return detections
    
    def detect_traffic_light_state(self, frame: np.ndarray, bbox: List[int]) -> str:
        """Detect traffic light color state"""
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return "unknown"
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Check for each color
        for color, (lower, upper) in self.traffic_light_colors.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            if np.sum(mask) > 100:  # Threshold for color detection
                return color
        
        return "unknown"
    
    def analyze_movement(self, prev_detections: List[Dict], curr_detections: List[Dict], 
                        time_diff: float) -> List[VideoEvent]:
        """Analyze object movement between frames"""
        events = []
        
        # Simple movement analysis (can be enhanced with tracking)
        for curr_det in curr_detections:
            if curr_det['class'] in ['car', 'truck', 'bus']:
                # Check for significant position changes
                for prev_det in prev_detections:
                    if prev_det['class'] == curr_det['class']:
                        prev_center = self._get_bbox_center(prev_det['bbox'])
                        curr_center = self._get_bbox_center(curr_det['bbox'])
                        
                        distance = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                         (curr_center[1] - prev_center[1])**2)
                        
                        if distance > 50:  # Threshold for significant movement
                            speed = distance / time_diff if time_diff > 0 else 0
                            events.append(VideoEvent(
                                timestamp=0,  # Will be set by caller
                                event_type="vehicle_movement",
                                description=f"{curr_det['class']} moving at estimated speed {speed:.1f} px/s",
                                confidence=curr_det['confidence']
                            ))
        
        return events
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        return ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""
    
    @abstractmethod
    async def generate_response(self, prompt: str, context: ConversationContext) -> str:
        pass
    
    @abstractmethod
    async def summarize_events(self, events: List[VideoEvent]) -> str:
        pass

class MockLLMInterface(LLMInterface):
    """Mock LLM interface for testing without external dependencies"""
    
    def __init__(self):
        self.responses = [
            "I can see there's interesting activity in this video. What specific aspect would you like me to focus on?",
            "Based on the analysis, I notice several events occurring throughout the video timeline.",
            "The video analysis shows various objects and movements. Would you like details about any particular timeframe?",
            "I've processed the video and can discuss the detected events, object movements, or any violations I found.",
            "The analysis reveals several key moments. What would you like to know more about?"
        ]
        self.response_index = 0
    
    async def generate_response(self, prompt: str, context: ConversationContext) -> str:
        """Generate mock conversational response"""
        prompt_lower = prompt.lower()
        
        # Handle specific queries
        if "summary" in prompt_lower:
            return f"Video Summary: I analyzed {len(context.video_events)} events across the video timeline. The analysis detected various types of activity including vehicle movements, pedestrian activity, and potential traffic situations."
        
        elif "violation" in prompt_lower or "illegal" in prompt_lower:
            violations = [e for e in context.video_events if any(word in e.description.lower() 
                         for word in ['violation', 'ran', 'against', 'illegal', 'speed'])]
            if violations:
                return f"I detected {len(violations)} potential violations:\n" + \
                       "\n".join([f"- {v.timestamp:.1f}s: {v.description}" for v in violations[:3]])
            else:
                return "I didn't detect any clear traffic violations in this video analysis."
        
        elif "when" in prompt_lower or "time" in prompt_lower:
            if context.video_events:
                events_by_time = sorted(context.video_events, key=lambda x: x.timestamp)[:5]
                timeline = "\n".join([f"- {e.timestamp:.1f}s: {e.description}" for e in events_by_time])
                return f"Here's a timeline of key events:\n{timeline}"
            else:
                return "No timed events have been detected yet."
        
        elif "how many" in prompt_lower or "count" in prompt_lower:
            event_types = {}
            for event in context.video_events:
                event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
            
            if event_types:
                counts = ", ".join([f"{count} {event_type.replace('_', ' ')}" for event_type, count in event_types.items()])
                return f"Event counts: {counts} (Total: {len(context.video_events)} events)"
            else:
                return "No events have been counted yet."
        
        elif "what" in prompt_lower and ("see" in prompt_lower or "detect" in prompt_lower):
            if context.video_events:
                unique_descriptions = list(set([e.description for e in context.video_events[:10]]))
                return f"I detected: {', '.join(unique_descriptions[:5])}{'...' if len(unique_descriptions) > 5 else ''}"
            else:
                return "I haven't detected any specific events yet."
        
        elif "where" in prompt_lower:
            return "The events occurred at various positions throughout the video frame. Most activity was detected in the central areas where vehicles and pedestrians typically move."
        
        elif "why" in prompt_lower:
            return "The detected events are based on object detection and movement analysis. The system identifies significant changes in object positions and classifies them as potential events of interest."
        
        elif "help" in prompt_lower:
            return "I can help you understand the video analysis! Ask me about: event summaries, violation detection, timing of events, object counts, or specific details about what was detected."
        
        else:
            # Cycle through generic responses
            response = self.responses[self.response_index % len(self.responses)]
            self.response_index += 1
            
            # Add context-specific information
            if context.video_events:
                response += f" I've analyzed {len(context.video_events)} events so far."
            
            return response
    
    async def summarize_events(self, events: List[VideoEvent]) -> str:
        """Generate mock event summary"""
        if not events:
            return "No significant events detected in the video."
        
        # Count event types
        event_types = {}
        total_confidence = 0
        
        for event in events:
            event_type = event.event_type.replace('_', ' ').title()
            event_types[event_type] = event_types.get(event_type, 0) + 1
            total_confidence += event.confidence
        
        avg_confidence = total_confidence / len(events) if events else 0
        
        # Create summary
        summary_parts = [
            f"Video Analysis Complete: {len(events)} events detected",
            f"Average detection confidence: {avg_confidence:.2f}",
            "Event breakdown:"
        ]
        
        for event_type, count in event_types.items():
            summary_parts.append(f"- {event_type}: {count}")
        
        # Add timeline info
        if events:
            duration = max([e.timestamp for e in events]) - min([e.timestamp for e in events])
            summary_parts.append(f"Analysis spans {duration:.1f} seconds")
        
        # Add notable events
        high_confidence_events = [e for e in events if e.confidence > 0.8]
        if high_confidence_events:
            summary_parts.append(f"High-confidence detections: {len(high_confidence_events)}")
        
        return "\n".join(summary_parts)

class HuggingFaceInterface(LLMInterface):
    """Free Hugging Face Transformers interface"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-large"):
        """
        Initialize with a free model. Options:
        - microsoft/DialoGPT-large: Conversational AI
        - google/flan-t5-large: Text generation
        - facebook/blenderbot-400M-distill: Chat bot
        - microsoft/GODEL-v1_1-large-seq2seq: Goal-oriented dialog
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        try:
            # Load model with memory optimization
            if torch.cuda.is_available():
                # Use 8-bit quantization to save GPU memory
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    bnb_8bit_compute_dtype=torch.float16
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto"
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info(f"Loaded model: {model_name}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # Fallback to pipeline
            self.pipeline = pipeline(
                "text-generation", 
                model=model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            self.model = None
    
    async def generate_response(self, prompt: str, context: ConversationContext) -> str:
        """Generate conversational response using Hugging Face model"""
        
        # Build context from conversation history and video analysis
        full_prompt = self._build_full_prompt(prompt, context)
        
        try:
            if self.model is not None:
                # Use model directly for better control
                inputs = self.tokenizer.encode(full_prompt + self.tokenizer.eos_token, 
                                             return_tensors='pt').to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs,
                        max_length=inputs.shape[1] + 150,
                        num_return_sequences=1,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Extract only the generated part
                response = response[len(full_prompt):].strip()
            else:
                # Use pipeline as fallback
                result = self.pipeline(
                    full_prompt,
                    max_length=len(full_prompt) + 100,
                    temperature=0.7,
                    do_sample=True
                )
                response = result[0]['generated_text'][len(full_prompt):].strip()
            
            return response if response else "I understand your question about the video analysis. Could you be more specific?"
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return self._fallback_response(prompt, context)
    
    async def summarize_events(self, events: List[VideoEvent]) -> str:
        """Summarize detected events"""
        if not events:
            return "No significant events detected in the video."
        
        events_text = "\n".join([
            f"- {event.timestamp:.1f}s: {event.description} (confidence: {event.confidence:.2f})"
            for event in events[:10]  # Limit to prevent token overflow
        ])
        
        prompt = f"""Video Analysis Summary:

Events detected:
{events_text}

Summary: This video contains {len(events)} detected events. """
        
        try:
            if self.model is not None:
                inputs = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs,
                        max_length=inputs.shape[1] + 200,
                        temperature=0.5,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                return summary[len(prompt):].strip()
            else:
                # Create rule-based summary as fallback
                return self._create_rule_based_summary(events)
                
        except Exception as e:
            logger.error(f"Summarization error: {e}")
            return self._create_rule_based_summary(events)
    
    def _build_full_prompt(self, user_message: str, context: ConversationContext) -> str:
        """Build complete prompt with context"""
        prompt_parts = []
        
        # Add system context
        prompt_parts.append("You are a video analysis assistant. You help users understand video content.")
        
        # Add video context if available
        if context.analysis_complete and context.video_summary:
            prompt_parts.append(f"Video Summary: {context.video_summary[:300]}...")
        
        # Add recent events
        if context.video_events:
            recent_events = context.video_events[-3:]  # Last 3 events
            events_text = "; ".join([f"{e.timestamp:.1f}s: {e.description}" for e in recent_events])
            prompt_parts.append(f"Recent events: {events_text}")
        
        # Add conversation history (limited)
        if context.conversation_history:
            last_exchange = context.conversation_history[-1]
            prompt_parts.append(f"Previous: User: {last_exchange['user'][:100]}... Assistant: {last_exchange['assistant'][:100]}...")
        
        # Add current user message
        prompt_parts.append(f"User: {user_message}")
        prompt_parts.append("Assistant:")
        
        return "\n".join(prompt_parts)
    
    def _fallback_response(self, prompt: str, context: ConversationContext) -> str:
        """Generate fallback response without model"""
        if "summary" in prompt.lower():
            return f"I found {len(context.video_events)} events in the video analysis."
        elif "violation" in prompt.lower():
            violations = [e for e in context.video_events if any(word in e.description.lower() 
                         for word in ['violation', 'ran', 'against', 'illegal'])]
            if violations:
                return f"I detected {len(violations)} potential violations in the video."
            return "No clear violations were detected."
        elif "event" in prompt.lower():
            if context.video_events:
                return f"The video contains {len(context.video_events)} detected events including vehicle movements and pedestrian activity."
            return "No events have been detected yet."
        else:
            return "I can help you analyze the video content. What specific aspect would you like to know about?"
    
    def _create_rule_based_summary(self, events: List[VideoEvent]) -> str:
        """Create summary using rules when model fails"""
        if not events:
            return "No events detected in the video."
        
        # Count event types
        event_types = {}
        violations = []
        
        for event in events:
            event_type = event.event_type
            event_types[event_type] = event_types.get(event_type, 0) + 1
            
            # Check for violations
            if any(word in event.description.lower() for word in ['violation', 'ran', 'against', 'illegal']):
                violations.append(event)
        
        summary = f"Video Analysis Summary:\n"
        summary += f"- Total events: {len(events)}\n"
        summary += f"- Event types: {', '.join([f'{k}: {v}' for k, v in event_types.items()])}\n"
        
        if violations:
            summary += f"- Violations detected: {len(violations)}\n"
            for v in violations[:3]:  # Show first 3 violations
                summary += f"  * {v.timestamp:.1f}s: {v.description}\n"
        
        # Timeline
        if events:
            duration = max([e.timestamp for e in events])
            summary += f"- Video duration analyzed: {duration:.1f} seconds\n"
        
        return summary

class GroqInterface(LLMInterface):
    """Free Groq API interface (requires free API key)"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or "free-tier"  # Groq offers free tier
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.model = "mixtral-8x7b-32768"  # Free model
    
    async def generate_response(self, prompt: str, context: ConversationContext) -> str:
        """Generate response using Groq API"""
        if not self.api_key or self.api_key == "free-tier":
            # Fallback to local processing
            return self._local_response(prompt, context)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        messages = [
            {"role": "system", "content": self._build_system_prompt(context)},
            {"role": "user", "content": prompt}
        ]
        
        data = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.7
        }
        
        try:
            response = requests.post(self.base_url, headers=headers, json=data, timeout=30)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                logger.warning(f"Groq API error: {response.status_code}")
                return self._local_response(prompt, context)
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            return self._local_response(prompt, context)
    
    async def summarize_events(self, events: List[VideoEvent]) -> str:
        """Summarize events using Groq or fallback"""
        if not events:
            return "No events detected in the video."
        
        # Use rule-based summary for reliability
        return self._create_rule_based_summary(events)
    
    def _local_response(self, prompt: str, context: ConversationContext) -> str:
        """Local response generation"""
        if "summary" in prompt.lower():
            return context.video_summary or f"Video analysis found {len(context.video_events)} events."
        elif "violation" in prompt.lower():
            violations = [e for e in context.video_events if "violation" in e.description.lower()]
            return f"Detected {len(violations)} potential violations." if violations else "No violations found."
        elif "when" in prompt.lower() or "time" in prompt.lower():
            if context.video_events:
                times = [f"{e.timestamp:.1f}s: {e.description}" for e in context.video_events[:5]]
                return "Key events timeline:\n" + "\n".join(times)
        return f"I can help analyze the video with {len(context.video_events)} detected events. What would you like to know?"
    
    def _build_system_prompt(self, context: ConversationContext) -> str:
        """Build system prompt"""
        return "You are a video analysis assistant. Provide helpful insights about detected events in videos."
    
    def _create_rule_based_summary(self, events: List[VideoEvent]) -> str:
        """Create summary using rules"""
        event_types = {}
        for event in events:
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
        
        summary = f"Video Analysis: {len(events)} events detected\n"
        for event_type, count in event_types.items():
            summary += f"- {event_type}: {count}\n"
        
        return summary

class AgenticVideoAssistant:
    """Main agentic assistant coordinating video analysis and conversation"""
    
    def __init__(self, llm_interface: LLMInterface):
        self.video_processor = VideoProcessor()
        self.llm = llm_interface
        self.context = ConversationContext()
        self.processing_queue = queue.Queue()
        self.is_processing = False
        
    async def process_video(self, video_path: str) -> None:
        """Process video and extract events"""
        logger.info(f"Starting video analysis: {video_path}")
        self.context.current_video_path = video_path
        self.context.analysis_complete = False
        self.is_processing = True
        
        try:
            # Extract frames
            frames = self.video_processor.extract_frames(video_path, frame_interval=30)
            logger.info(f"Extracted {len(frames)} frames")
            
            events = []
            prev_detections = None
            
            # Process each frame
            for i, (timestamp, frame) in enumerate(frames):
                detections = self.video_processor.detect_objects(frame)
                
                # Analyze movement if we have previous frame
                if prev_detections:
                    time_diff = timestamp - frames[i-1][0] if i > 0 else 1.0
                    movement_events = self.video_processor.analyze_movement(
                        prev_detections, detections, time_diff
                    )
                    
                    for event in movement_events:
                        event.timestamp = timestamp
                        events.append(event)
                
                # Detect specific events
                for detection in detections:
                    if detection['class'] == 'traffic light':
                        light_state = self.video_processor.detect_traffic_light_state(
                            frame, detection['bbox']
                        )
                        events.append(VideoEvent(
                            timestamp=timestamp,
                            event_type="traffic_light",
                            description=f"Traffic light showing {light_state}",
                            confidence=detection['confidence'],
                            bounding_box=tuple(detection['bbox'])
                        ))
                    
                    elif detection['class'] == 'person':
                        events.append(VideoEvent(
                            timestamp=timestamp,
                            event_type="pedestrian_detected",
                            description="Pedestrian present in scene",
                            confidence=detection['confidence'],
                            bounding_box=tuple(detection['bbox'])
                        ))
                
                prev_detections = detections
            
            self.context.video_events = events
            
            # Generate summary
            if events:
                self.context.video_summary = await self.llm.summarize_events(events)
            else:
                self.context.video_summary = "No significant events detected in the video."
            
            self.context.analysis_complete = True
            logger.info(f"Video analysis complete. Found {len(events)} events.")
            
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            self.context.video_summary = f"Error processing video: {str(e)}"
        finally:
            self.is_processing = False
    
    async def chat(self, user_message: str) -> str:
        """Handle chat interactions"""
        if not self.context.analysis_complete and not self.is_processing:
            return "Please upload a video first for me to analyze."
        
        if self.is_processing:
            return "I'm still analyzing your video. Please wait a moment..."
        
        # Generate response using LLM
        response = await self.llm.generate_response(user_message, self.context)
        
        # Update conversation history
        self.context.conversation_history.append({
            "user": user_message,
            "assistant": response,
            "timestamp": datetime.now().isoformat()
        })
        
        return response
    
    def get_events_by_type(self, event_type: str) -> List[VideoEvent]:
        """Filter events by type"""
        return [event for event in self.context.video_events if event.event_type == event_type]
    
    def get_events_in_timerange(self, start_time: float, end_time: float) -> List[VideoEvent]:
        """Get events within a time range"""
        return [
            event for event in self.context.video_events 
            if start_time <= event.timestamp <= end_time
        ]
    
    def get_video_stats(self) -> Dict[str, Any]:
        """Get statistics about the analyzed video"""
        if not self.context.video_events:
            return {"total_events": 0}
        
        event_types = {}
        for event in self.context.video_events:
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
        
        return {
            "total_events": len(self.context.video_events),
            "event_types": event_types,
            "analysis_complete": self.context.analysis_complete,
            "video_duration": max([e.timestamp for e in self.context.video_events]) if self.context.video_events else 0
        }

# Example usage and demo
async def main():
    """Demo of the video chat assistant with free AI models"""
    
    print("Available AI Interfaces:")
    print("1. Hugging Face Transformers (Completely Free)")
    print("2. Groq API (Free tier available)")
    print("3. Mock Interface (For testing)")
    
    choice = input("Select interface (1-3): ").strip()
    
    if choice == "1":
        print("Loading Hugging Face model (this may take a moment)...")
        try:
            # Try different models based on available resources
            if torch.cuda.is_available():
                print("GPU detected - using larger model")
                llm_interface = HuggingFaceInterface("microsoft/DialoGPT-large")
            else:
                print("CPU only - using smaller model")
                llm_interface = HuggingFaceInterface("microsoft/DialoGPT-medium")
        except Exception as e:
            print(f"Error loading Hugging Face model: {e}")
            print("Falling back to mock interface...")
            llm_interface = MockLLMInterface()
    
    elif choice == "2":
        groq_key = input("Enter Groq API key (or press Enter for local fallback): ").strip()
        llm_interface = GroqInterface(groq_key if groq_key else None)
    
    else:
        llm_interface = MockLLMInterface()
    
    # Create assistant
    assistant = AgenticVideoAssistant(llm_interface)
    
    print("\n" + "="*50)
    print("🎥 Agentic Video Understanding Chat Assistant")
    print("="*50)
    print("Commands:")
    print("- 'load <video_path>' to analyze a video")
    print("- 'webcam' to analyze webcam stream (5 seconds)")
    print("- 'stats' to see analysis statistics")
    print("- 'events <type>' to filter events by type")
    print("- 'time <start> <end>' to get events in time range")
    print("- 'quit' to exit")
    print("- Any other message will be treated as a chat query")
    print("="*50)
    
    while True:
        user_input = input("\n🎯 You: ").strip()
        
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break
            
        elif user_input.lower().startswith('load '):
            video_path = user_input[5:].strip()
            print(f"🔄 Loading and analyzing video: {video_path}")
            try:
                await assistant.process_video(video_path)
                print("✅ Video analysis complete! Ask me anything about it.")
            except Exception as e:
                print(f"❌ Error loading video: {e}")
                
        elif user_input.lower() == 'webcam':
            print("📹 Capturing from webcam for 5 seconds...")
            try:
                # Capture webcam for demo
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    # Save a short video clip
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter('temp_webcam.mp4', fourcc, 20.0, (640, 480))
                    
                    import time
                    start_time = time.time()
                    while time.time() - start_time < 5:  # 5 seconds
                        ret, frame = cap.read()
                        if ret:
                            out.write(frame)
                            cv2.imshow('Recording...', frame)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                    
                    cap.release()
                    out.release()
                    cv2.destroyAllWindows()
                    
                    await assistant.process_video('temp_webcam.mp4')
                    print("✅ Webcam analysis complete!")
                else:
                    print("❌ Could not access webcam")
            except Exception as e:
                print(f"❌ Webcam error: {e}")
                
        elif user_input.lower() == 'stats':
            stats = assistant.get_video_stats()
            print(f"📊 Video Statistics:")
            for key, value in stats.items():
                print(f"   {key}: {value}")
                
        elif user_input.lower().startswith('events '):
            event_type = user_input[7:].strip()
            events = assistant.get_events_by_type(event_type)
            print(f"🔍 Found {len(events)} events of type '{event_type}':")
            for event in events[:5]:  # Show first 5
                print(f"   {event.timestamp:.1f}s: {event.description}")
                
        elif user_input.lower().startswith('time '):
            try:
                parts = user_input[5:].split()
                start_time, end_time = float(parts[0]), float(parts[1])
                events = assistant.get_events_in_timerange(start_time, end_time)
                print(f"⏰ Found {len(events)} events between {start_time}s and {end_time}s:")
                for event in events:
                    print(f"   {event.timestamp:.1f}s: {event.description}")
            except:
                print("❌ Usage: time <start_seconds> <end_seconds>")
                
        else:
            print("🤖 Assistant: ", end="")
            response = await assistant.chat(user_input)
            print(response)

# Additional utility functions
def create_demo_video():
    """Create a simple demo video for testing"""
    import os
    
    if os.path.exists('demo_video.mp4'):
        return 'demo_video.mp4'
    
    try:
        # Create a simple video with moving shapes
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('demo_video.mp4', fourcc, 20.0, (640, 480))
        
        for i in range(100):  # 5 seconds at 20 fps
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Moving rectangle (simulating a car)
            x = (i * 5) % 600
            cv2.rectangle(frame, (x, 200), (x + 100, 250), (0, 255, 0), -1)
            
            # Static circle (simulating a traffic light)
            cv2.circle(frame, (500, 100), 30, (0, 0, 255), -1)
            
            # Moving circle (simulating a person)
            y = 300 + int(50 * np.sin(i * 0.2))
            cv2.circle(frame, (100, y), 20, (255, 0, 0), -1)
            
            out.write(frame)
        
        out.release()
        print("✅ Created demo video: demo_video.mp4")
        return 'demo_video.mp4'
        
    except Exception as e:
        print(f"❌ Error creating demo video: {e}")
        return None

def install_dependencies():
    """Check and install required dependencies"""
    import subprocess
    import sys
    
    required_packages = [
        'torch',
        'transformers',
        'ultralytics',
        'sentence-transformers',
        'requests',
        'opencv-python',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing packages: {', '.join(missing_packages)}")
        install = input("Install missing packages? (y/n): ").lower().strip()
        
        if install == 'y':
            for package in missing_packages:
                print(f"Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print("✅ All packages installed!")
        else:
            print("⚠️  Some features may not work without required packages.")

if __name__ == "__main__":
    print("🚀 Starting Agentic Video Understanding Chat Assistant...")
    
    # Check dependencies
    try:
        import torch
        import transformers
        print("✅ Core dependencies available")
    except ImportError:
        print("⚠️  Installing dependencies...")
        install_dependencies()
    
    # Option to create demo video
    create_demo = input("Create demo video for testing? (y/n): ").lower().strip()
    if create_demo == 'y':
        demo_path = create_demo_video()
        if demo_path:
            print(f"Demo video created at: {demo_path}")
            print("You can use 'load demo_video.mp4' to test the system")
    
    # Run the main application
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Application error: {e}")
        logger.error(f"Application error: {e}", exc_info=True)