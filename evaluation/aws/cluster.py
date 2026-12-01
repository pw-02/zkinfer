"""Explicit EC2 lifecycle primitives. Not yet connected to campaign execution."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import uuid

class Cluster:
    def __init__(self, cfg, ledger):
        import boto3
        self.cfg = cfg
        self.ledger = Path(ledger)
        self.ec2 = boto3.client("ec2", region_name=cfg["region"])
        self.id = uuid.uuid4().hex
        self.instances = []
        self.expires = (datetime.now(timezone.utc) + timedelta(
            hours=cfg["max_runtime_hours"])).isoformat()

    def _save(self):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps({"cluster": self.id,
            "region": self.cfg["region"], "instances": self.instances,
            "expires": self.expires}, indent=2))

    def __enter__(self):
        if self.ledger.exists():
            raise FileExistsError(self.ledger)
        for key in ("ami_id", "subnet_id", "security_group_id", "instance_profile"):
            if not self.cfg.get(key):
                raise ValueError(f"Missing AWS setting: {key}")
        self._save()
        return self

    def launch(self, role, count):
        if role not in ("coordinator", "prover") or count < 1:
            raise ValueError("Invalid role or count")
        c = self.cfg
        image = self.ec2.describe_images(ImageIds=[c["ami_id"]])["Images"][0]
        tags = [{"Key": k, "Value": v} for k,v in {
            "Project": "zkinfer-evaluation", "Cluster": self.id,
            "Role": role, "ExpiresAt": self.expires}.items()]
        response = self.ec2.run_instances(
            ImageId=c["ami_id"], InstanceType=c[role]["instance_type"],
            MinCount=count, MaxCount=count, SubnetId=c["subnet_id"],
            SecurityGroupIds=[c["security_group_id"]],
            IamInstanceProfile={"Name": c["instance_profile"]},
            MetadataOptions={"HttpTokens": "required"},
            BlockDeviceMappings=[{"DeviceName": image["RootDeviceName"],
                "Ebs": {"VolumeSize": c[role]["disk_gib"],
                        "VolumeType": "gp3", "DeleteOnTermination": True,
                        "Encrypted": True}}],
            TagSpecifications=[{"ResourceType": t, "Tags": tags}
                               for t in ("instance", "volume")],
            ClientToken=f"{self.id}-{role}")
        ids = [i["InstanceId"] for i in response["Instances"]]
        self.instances.extend(ids)
        self._save()
        self.ec2.get_waiter("instance_running").wait(InstanceIds=ids)
        return ids

    def close(self):
        # Discover tagged instances as well, including ambiguous launch responses.
        found = self.ec2.describe_instances(Filters=[
            {"Name":"tag:Cluster","Values":[self.id]},
            {"Name":"instance-state-name","Values":["pending","running","stopping","stopped"]}])
        ids = set(self.instances)
        ids.update(i["InstanceId"] for r in found["Reservations"] for i in r["Instances"])
        if ids:
            self.ec2.terminate_instances(InstanceIds=sorted(ids))
            self.ec2.get_waiter("instance_terminated").wait(InstanceIds=sorted(ids))

    def __exit__(self, *exc):
        self.close()
