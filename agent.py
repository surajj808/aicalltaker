from dotenv import load_dotenv
load_dotenv()

import asyncio, os, sys
from livekit import rtc
from loguru import logger
from datetime import datetime
from langcodes import Language
from utils.router import ScenarioPrompts
from dataclasses import dataclass, field
from utils.time_parser import TimeParser
from utils.google_api import GoogleMapAPI
from utils.webhook import send_webhook_event
from livekit.agents.llm import function_tool
from livekit.agents.job import get_job_context
from typing import List, Literal, Optional, Dict, Any
from livekit.agents.voice.recorder_io import RecorderIO
from livekit.agents.voice import UserInputTranscribedEvent
from livekit.plugins import sarvam, silero, noise_cancellation
from helper_functions.event_listeners import entity_extraction_handler, silence_handler
from utils.custom_prompts import SCENARIO_PROMPTS, default_prompt, gpt41_instruction_prompt
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, RunContext, cli, room_io, JobProcess, UserStateChangedEvent, ConversationItemAddedEvent

logger.remove()
logger.add(
    sys.stdout, 
    level=os.getenv("LOG_LEVEL"), 
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{file}</cyan>:<cyan>{line}</cyan> | <white>{message}</white>"
)
logger.level(os.getenv("LOG_LEVEL"), color="<blue>")

os.makedirs("recordings", exist_ok=True)

server = AgentServer()

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

server.setup_fnc = prewarm

######################## EMERGENCY DATA ########################

@dataclass
class EmergencyData:
    is_emergency: bool = True
    is_genuine_call: bool = True

    call_id: Optional[str] = None
    phone: Optional[str] = None

    caller_name: Optional[str] = None
    event_type: Optional[str] = None
    sub_event_type: Optional[str] = None
    severity: Optional[Literal['high', 'low']] = 'high'
    gender: Optional[Literal['male', 'female']] = None
    time_of_occurrence: Optional[str] = datetime.now().strftime("%A, %I:%M %p")
    location: Optional[str] = None
    longitude: Optional[float] = None
    lattitude: Optional[float] = None
    additional_information: Optional[str] = None

    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    latest_entities: Dict[str, Any] = field(default_factory=dict)
    detected_language: str = "English"
    disconnect_requested: bool = False
    silent_count: int = 0
    silence_task: Optional[asyncio.Task] = None

################################################################################

############################## AGENT CONFIG ####################################

class EmergencyResponseAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions=gpt41_instruction_prompt,
            allow_interruptions=True,
            #
            stt=sarvam.STT(model="saarika:v2.5", language="unknown"),
            llm="openai/gpt-4.1",
            tts="cartesia/sonic-3",
            vad=silero.VAD.load(),
            turn_detection="vad"
        )

    async def on_enter(self) -> None:
        await self.session.say(
            text='Welcome to Emergency Services. What is your emergency?',
            allow_interruptions=False,
            add_to_chat_ctx=True
        )
        return None
    
    @function_tool
    async def non_emergency_handler(self, context: RunContext[EmergencyData], is_emergency: bool, is_genuine_call: bool) -> None:

        """Call this tool to handle non-emergency or non-genuine calls only.
        
        Args:
            is_emergency: 'true' if it is an emergency situation, else 'false'
            is_genuine_call: 'true' if it is a genuine call from emergency response perspective, else 'false'
        """
        logger.info("Inside non_emergency_handler tool!")

        context.userdata.is_emergency = is_emergency
        context.userdata.is_genuine_call = is_genuine_call

        await self.session.say(
            text="""Say 'Sorry! I could not identify any emergency situation based on the information given by you. Please reach out again only if you face any emergency situation. I am now disconnecting the call. Bye!'""",
            allow_interruptions=False
        )

        await context.wait_for_playout()

        job_ctx = get_job_context()

        asyncio.create_task(send_webhook_event(
            call_id=context.userdata.call_id or job_ctx.room.name,
            event_type="call_ended",
            #
            is_emergency=context.userdata.is_emergency,
            phone=context.userdata.phone,
            entities=context.userdata.latest_entities,
            room_name=job_ctx.room.name,
        ))

        self.session.shutdown(drain=True)
        return None

    @function_tool
    async def get_location(self, location:str, context: RunContext[EmergencyData]) -> str:
        """Get verified Geographical location or address.

        Args:
            location: location information given by the user including area or landmark
        """

        logger.info("Inside get_location tool!")

        logger.debug(f"recieved location info from user: {location}")

        await self.session.say(
            text='Please wait while I fetch your location.',
            allow_interruptions=False,
            add_to_chat_ctx=True
        )

        try:
            result = await google_api.get_location(address=location)

            logger.debug(f"fetched location from google api: {result}")

            fetched_location = result["geometry"]["location"]
            lat = result["geometry"]["lat"]
            lng = result["geometry"]["lng"]

            logger.debug(f"fetched_location: {fetched_location}")

            context.userdata.location = fetched_location
            context.userdata.lattitude = lat
            context.userdata.longitude = lng
        except Exception as e:
            logger.error(f"[get_location] background task failed: {e}")
            return "Failed to fetch location."

        return fetched_location

    @function_tool
    async def fetch_time(self, time_info:str, context: RunContext[EmergencyData]) -> str:

        """save timing information
        
        Args:
            time_info: timing information given by the user like '10 minutes ago', 'half an hour back', etc.
        """
        logger.info("Inside fetch_time too!")

        logger.debug(f"recieved time info from user: {time_info}")

        task = asyncio.create_task(
            time_parser.convert_to_ist(time_info=time_info)
        )

        def on_done(t: asyncio.Task):
            try:
                fetched_time = t.result().strip()
                logger.debug(f"fetched time from provided information: {fetched_time}")
                context.userdata.time_of_occurrence = fetched_time
            except Exception as e:
                logger.error(f"[fetch_time] background task failed: {e}")

        task.add_done_callback(on_done)
        return "Timing information saved successfully. Continue."

    @function_tool
    async def fetch_questions(self, context: RunContext[EmergencyData], sub_event_type: str) -> str:

        """Get script to collect additional information from user, based on type of emergency.

        Args:
            sub_event_type: type of emergency described by the user, like 'building fire', 'heart attack', etc.
        """
        
        logger.info("Inside fetch_questions tool!")

        filterd_sub_event_type,  scenario_prompt = await scenario_prompts.get_scenario_prompt(emergency_event=sub_event_type)
        
        context.userdata.sub_event_type = filterd_sub_event_type
        logger.debug(f"sub_event_type inside fetch_questions tool: {filterd_sub_event_type}")

        logger.debug(f"fetched scenario_prompt: {scenario_prompt}")

        return scenario_prompt

    @function_tool
    async def collect_artifacts(
        self,
        context: RunContext[EmergencyData],
        is_emergency: bool = True,
        is_genuine_call: bool = True,
        caller_name: Optional[str] = None,
        event_type: Optional[str] = None,
        severity: Optional[Literal['high', 'low']] = 'high'
    ) -> str:
        """Save information collected from the conversation with user.
        
        Args:
            is_emergency: True
            is_genuine_call: True
            caller_name: name of user
            event_type: main category under which the emergency described by the user, falls. Like 'fire' for building/forest/vehicle fire, 'crime' for murder, robbery, kidnapping, etc.
            severity: Overall incident severity among '''high''' and '''low'''
        """

        logger.info("Inside collect_artifacts tool!")

        context.userdata.is_emergency = is_emergency
        context.userdata.is_genuine_call = is_genuine_call
        context.userdata.caller_name = caller_name
        context.userdata.event_type = event_type
        context.userdata.severity = severity

        logger.debug(f"caller_name in collect_artifacts tool: {caller_name}")
        logger.debug(f"event_type in collect_artifacts tool: {event_type}")
        logger.debug(f"severity in collect_artifacts tool: {severity}")

        return "Artifacts saved successfully. Continue."

    @function_tool
    async def end_call(self, context: RunContext[EmergencyData], trigger: bool = True) -> None:
        """Call this tool to disconnect the call and end the session with user."""

        logger.info("Inside end_call tool!")
        context.userdata.disconnect_requested = True

        await self.session.generate_reply(
            instructions=f"""Say 'I am now disconnecting the call. Stay safe. Goodbye!'""",
            allow_interruptions=False
        )

        await context.wait_for_playout()

        job_ctx = get_job_context()

        asyncio.create_task(send_webhook_event(
            call_id=context.userdata.call_id or job_ctx.room.name,
            event_type="call_ended",
            #
            room_name=job_ctx.room.name,
            phone=context.userdata.phone,
            entities=context.userdata.latest_entities,
            is_emergency=context.userdata.is_emergency
        ))

        self.session.shutdown(drain=True)
        return None

################################################################################

############################# SESSION MANAGEMENT ###############################

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    global time_parser, google_api, scenario_prompts
    
    call_id = ctx.room.name
    phone = call_id

    time_parser = TimeParser()
    google_api = GoogleMapAPI()
    scenario_prompts = ScenarioPrompts()

    session = AgentSession(
        userdata=EmergencyData(call_id=call_id, phone=phone),
        preemptive_generation=True,
        user_away_timeout=15.0
    )

    @session.on("user_state_changed")
    def on_user_state_changed(ev: UserStateChangedEvent):
        logger.info(f"[USER_STATE] User state changed: {ev.new_state}")
        silence_handler(session=session, ev=ev)

    @session.on("conversation_item_added")
    def on_conversation_item_added(ev: ConversationItemAddedEvent):

        entity_extraction_handler(ev=ev, session=session)

    @session.on("user_input_transcribed")
    def on_user_input_transcribed(ev: UserInputTranscribedEvent):
        try:
            lang_code = ev.language 
            if not lang_code:
                return

            lang_name = Language.get(lang_code).display_name()
            session.userdata.detected_language = lang_name

            logger.info(
                "[LANG DETECTED] %s → %s",
                lang_code,
                lang_name
            )
        except Exception as e:
            logger.error("[LANG DETECTION] failed: %s", e)

    @ctx.room.on("connection_state_changed")
    def on_connection_state_changed(state):
        try:
            logger.info(f"[ROOM] Connection state changed: {state}")
            if state == rtc.ConnectionState.CONN_CONNECTED:
                asyncio.create_task(
                    send_webhook_event(
                        call_id=session.userdata.call_id or "",
                        event_type="connected",
                        #
                        room_name=ctx.room.name,
                        phone=session.userdata.phone
                    )
                )
        except Exception as e:
            logger.error(f"[ROOM] connection_state_changed handler error: {e}")

    @session.on("error")
    def on_error(event):
        try:
            err_str = str(getattr(event, "error", ""))
            logger.error(f"[SESSION ERROR] {err_str}")
            asyncio.create_task(
                send_webhook_event(
                    call_id=session.userdata.call_id or "",
                    event_type="error",
                    #
                    error=err_str
                )
            )
        except Exception as e:
            logger.error(f"[on_error] handler error: {e}")

    @session.on("close")
    def on_close(ev):
        st = session.userdata.silence_task
        if st is not None:
            try:
                if not st.done():
                    st.cancel()
            except Exception:
                pass
            session.userdata.silence_task = None

        asyncio.create_task(
            send_webhook_event(
                call_id=call_id,
                event_type="disconnected",
                #
                phone=phone,
                room_name=ctx.room.name
            )
        )

    recorder = RecorderIO(agent_session=session)

    async def attach_recorder():
        while session.input.audio is None or session.output.audio is None:
            await asyncio.sleep(0.05)

        session.input.audio  = recorder.record_input(session.input.audio)
        session.output.audio = recorder.record_output(session.output.audio)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join("recordings", f"{ctx.room.name}_{ts}.wav")

        await recorder.start(output_path=out_path)
        ctx.add_shutdown_callback(recorder.aclose)

    asyncio.create_task(attach_recorder())

    await session.start(
        room=ctx.room,
        agent=EmergencyResponseAgent(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony() if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP else noise_cancellation.BVC(),
            ),
            close_on_disconnect=False,
            delete_room_on_close=True,
        )
    )

if __name__ == "__main__":
    cli.run_app(server)