from values import wire
class ProgramBoundary(BaseException):
    def __init__(self, value):
        self.value = value


class ProgramFlowAPI:
    async def continue_with(self, code: str, *, description: str, progress: dict, facts: dict | None = None):
        """End this Python segment and execute the supplied code in the same
        episode namespace without another Astra request. progress is your
        explicit continuation state, not verified physical truth. Each segment
        consumes one cell and retains the existing per-cell deadline. Receipts,
        source code and intermediate output remain saved under the active
        Effect Thread. Exceptions/cancellation prevent continuation. Never
        catch ProgramBoundary or BaseException around this call.
        """
        value = await self._tools.program_boundary(wire({'kind': 'continue', 'code': code,
            'description': description, 'progress': progress, 'facts': {} if facts is None else facts}))
        raise ProgramBoundary(value)

    async def handoff(self, question: str, *, progress: dict, facts: dict | None = None,
                      observe: dict | None = None, cameras: list[str] | None = None, operation: dict | None = None):
        """End this segment and return a concrete unresolved decision to Astra.
        progress/facts are caller-authored. observe has the same {id,evidence?,
        long_context?} shape as transition_observe and can use steps computed
        during this program. Selected consultation runs after Python stops;
        its advice never resumes execution. No need to print complete receipts.
        Never catch ProgramBoundary or BaseException around this call.
        """
        after = {}
        if observe is not None:
            after['observe'] = observe
        if cameras is not None:
            after['cameras'] = cameras
        value = await self._tools.program_boundary(wire({'kind': 'decision', 'question': question,
            'progress': progress, 'facts': {} if facts is None else facts, 'after': after, **({} if operation is None else {'operation': operation})}))
        raise ProgramBoundary(value)
