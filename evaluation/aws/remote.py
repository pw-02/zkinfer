"""SSM command submission and bounded status polling."""
import time

def send(ssm, instance_ids, commands, timeout_sec=3600):
    return ssm.send_command(InstanceIds=instance_ids,
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": list(commands), "executionTimeout":[str(timeout_sec)]},
        TimeoutSeconds=600)["Command"]["CommandId"]

def wait(ssm, command_id, instance_id, timeout_sec=3600):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            result = ssm.get_command_invocation(CommandId=command_id, InstanceId=instance_id)
        except ssm.exceptions.InvocationDoesNotExist:
            time.sleep(2)
            continue
        if result["Status"] == "Success":
            return result
        if result["Status"] not in ("Pending", "InProgress", "Delayed", "Cancelling"):
            raise RuntimeError(f"SSM command failed: {result}")
        time.sleep(2)
    ssm.cancel_command(CommandId=command_id, InstanceIds=[instance_id])
    raise TimeoutError(command_id)
