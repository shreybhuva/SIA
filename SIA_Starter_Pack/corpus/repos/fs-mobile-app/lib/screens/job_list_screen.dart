import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../models/work_order.dart';
import '../services/api_client.dart';
import '../services/sync_queue.dart';
import 'job_detail_screen.dart';

class JobListScreen extends StatefulWidget {
  const JobListScreen({super.key});
  @override
  State<JobListScreen> createState() => _JobListScreenState();
}

class _JobListScreenState extends State<JobListScreen> {
  late Future<List<WorkOrder>> jobs;

  @override
  void initState() {
    super.initState();
    jobs = ApiClient().todaysJobs('me');
  }

  @override
  Widget build(BuildContext context) {
    final pending = context.watch<SyncQueue>().pending;
    return Scaffold(
      appBar: AppBar(title: const Text("Today's jobs"), actions: [
        if (pending > 0) Padding(padding: const EdgeInsets.all(16), child: Text('Sync pending: $pending')),
      ]),
      body: FutureBuilder<List<WorkOrder>>(
        future: jobs,
        builder: (c, s) => !s.hasData
            ? const Center(child: CircularProgressIndicator())
            : ListView(children: [
                for (final wo in s.data!)
                  ListTile(
                    title: Text(wo.address),
                    subtitle: Text('${wo.serviceType} - fault ${wo.faultCode}'),
                    onTap: () => Navigator.push(c, MaterialPageRoute(builder: (_) => JobDetailScreen(job: wo))),
                  ),
              ]),
      ),
    );
  }
}
