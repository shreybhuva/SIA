import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:provider/provider.dart';
import '../models/work_order.dart';
import '../services/sync_queue.dart';
import 'troubleshooting_screen.dart';

class JobDetailScreen extends StatefulWidget {
  final WorkOrder job;
  const JobDetailScreen({super.key, required this.job});
  @override
  State<JobDetailScreen> createState() => _JobDetailScreenState();
}

class _JobDetailScreenState extends State<JobDetailScreen> {
  final notes = TextEditingController();

  Future<void> addPhoto() async {
    final img = await ImagePicker().pickImage(source: ImageSource.camera);
    if (img != null) setState(() => widget.job.photoPaths.add(img.path));
  }

  @override
  Widget build(BuildContext context) {
    final job = widget.job;
    return Scaffold(
      appBar: AppBar(title: Text('Job ${job.id}')),
      body: ListView(padding: const EdgeInsets.all(16), children: [
        Text(job.address, style: Theme.of(context).textTheme.titleLarge),
        Text('Fault code: ${job.faultCode}'),
        FilledButton(
            onPressed: () => Navigator.push(context,
                MaterialPageRoute(builder: (_) => TroubleshootingScreen(faultCode: job.faultCode))),
            child: const Text('Guided troubleshooting')),
        OutlinedButton(onPressed: addPhoto, child: Text('Photos (${job.photoPaths.length})')),
        TextField(controller: notes, decoration: const InputDecoration(labelText: 'Notes')),
        FilledButton(
            onPressed: () {
              job.notes = notes.text;
              job.status = 'completed';
              context.read<SyncQueue>().enqueue(job);
              Navigator.pop(context);
            },
            child: const Text('Complete job')),
      ]),
    );
  }
}
